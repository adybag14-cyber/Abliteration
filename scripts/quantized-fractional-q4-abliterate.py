#!/usr/bin/env python3
"""Auditable selective post-norm-folded abliteration for packed fractional_q4 checkpoints.

Designed for quantization-aware-trained INT4/W4A8 checkpoints (such as Meta
Muse-Glimmer-1.5-30B-INT4) whose linear weights are stored as:
  - <prefix>.weight_packed  (uint8 [N, K/2], low nibble = even col, high = odd col)
  - <prefix>.weight_scale   (float16 [N, K/group_size])
  - <prefix>.weight_offset  (float16 [N, K/group_size], fractional zero-point)

Only the selected layers' residual writers (o_proj and/or down_proj) are
dequantized, projected in folded post-norm residual coordinates with optional
column-norm preservation, and re-quantized using grid-preserving fractional_q4
(closed-form MSE offset refinement + original-grid retention). Every untouched
tensor and untouched shard (including vision encoders) is copied byte-for-byte
with SHA-256 provenance recorded in edit-manifest.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load, save, save_file

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from abliteration_math import (  # noqa: E402
    apply_post_norm_folded,
    apply_subspace,
    dequantize_fractional_q4,
    dqa_project_fractional_q4,
    q4_scale_offset_gradients,
    q4_scale_offset_reparam,
    quantize_fractional_q4_grid_preserving,
    rdqa_fold_fractional_q4,
)
from checkpoint_tools import parse_layers, sha256  # noqa: E402

MODULE_SUFFIX = {
    "o_proj": ("self_attn.o_proj", "post_attention_layernorm.weight"),
    "down_proj": ("mlp.down_proj", "post_feedforward_layernorm.weight"),
}


def detect_layer_prefix(weight_map: dict[str, str]) -> str:
    for key in weight_map:
        if key.startswith("model.language_model.layers."):
            return "model.language_model.layers"
        if key.startswith("model.layers."):
            return "model.layers"
    raise ValueError("cannot detect transformer layer prefix in weight_map")


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def load_weight_map(model_dir: Path) -> dict[str, str]:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        return json.loads(idx.read_text(encoding="utf-8"))["weight_map"]
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"no .safetensors found in {model_dir}")
    wmap: dict[str, str] = {}
    for sh in shards:
        with safe_open(str(sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                wmap[k] = sh.name
    return wmap


def apply_fractional_q4_surgery(
    model_dir: Path,
    out_dir: Path,
    layers: list[int],
    modules: list[str],
    directions: dict[int, torch.Tensor] | torch.Tensor,
    layer_alphas: dict[int, float] | float = 1.0,
    *,
    fold_post_norms: bool = True,
    delta_offset: float = 1.0,
    norm_preserving: bool = True,
    use_dqa: bool = True,
    group_size: int = 256,
    refine_iters: int = 2,
) -> dict:
    """Atomically apply selective post-norm-folded abliteration to a packed fractional_q4 checkpoint.

    When use_dqa=True (recommended default), applies Directional Quantized Abliteration (DQA)
    directly on uint4 nibbles while leaving weight_scale and weight_offset 100% bit-identical.
    """
    model_dir = model_dir.resolve(strict=True)
    out_dir = out_dir.resolve()
    if out_dir.exists() or out_dir == model_dir or model_dir in out_dir.parents:
        raise ValueError("output must be a new directory outside the source checkpoint")
    if not layers:
        raise ValueError("layers must be non-empty")
    if not set(modules) <= set(MODULE_SUFFIX):
        raise ValueError(f"unsupported modules {modules}; choose from {sorted(MODULE_SUFFIX)}")

    wmap = load_weight_map(model_dir)
    layer_prefix = detect_layer_prefix(wmap)

    # Read tensors only as needed via safe_open handles
    handles: dict[str, object] = {}
    for sh in sorted(set(wmap.values())):
        handles[sh] = safe_open(str(model_dir / sh), framework="pt", device="cpu")

    def get_t(key: str) -> torch.Tensor:
        if key not in wmap:
            raise KeyError(f"missing expected tensor: {key}")
        return handles[wmap[key]].get_tensor(key)

    updated: dict[str, torch.Tensor] = {}
    metrics_per_matrix: dict[str, dict[str, float]] = {}

    for li in layers:
        alpha = float(layer_alphas[li] if isinstance(layer_alphas, dict) else layer_alphas)
        if alpha <= 0.0:
            continue
        r = directions[li] if isinstance(directions, dict) else directions
        for mod in modules:
            subpath, post_norm_rel = MODULE_SUFFIX[mod]
            pfx = f"{layer_prefix}.{li}.{subpath}"
            wp = get_t(f"{pfx}.weight_packed")
            ws = get_t(f"{pfx}.weight_scale")
            wo = get_t(f"{pfx}.weight_offset")
            pn_w = get_t(f"{layer_prefix}.{li}.{post_norm_rel}") if fold_post_norms else None

            if use_dqa:
                new_p, dqa_st = dqa_project_fractional_q4(
                    wp, ws, wo, r, pn_w, alpha=alpha, delta_offset=delta_offset, group_size=group_size
                )
                metrics_per_matrix[pfx] = {
                    "mode": "dqa",
                    "alpha": alpha,
                    "removed_pct": round(dqa_st["removed_pct"], 3),
                    "codes_changed_pct": round(dqa_st["codes_changed_pct"], 4),
                    "rel_delta": round(dqa_st["rel_w_delta"], 6),
                }
                updated[f"{pfx}.weight_packed"] = new_p
            else:
                w_orig = dequantize_fractional_q4(wp, ws, wo, group_size=group_size)
                if fold_post_norms:
                    w_new = apply_post_norm_folded(
                        w_orig, r, pn_w, alpha=alpha, norm_preserving=norm_preserving, delta_offset=delta_offset
                    )
                else:
                    w_new = apply_subspace(w_orig, r, alpha=alpha)
                new_p, new_s, new_o = quantize_fractional_q4_grid_preserving(
                    w_new, orig_scale=ws, orig_offset=wo, group_size=group_size, refine_iters=refine_iters
                )
                w_rec = dequantize_fractional_q4(new_p, new_s, new_o, group_size=group_size)
                rel_delta = float((w_new - w_orig).norm() / (w_orig.norm() + 1e-8))
                requant_err = float((w_rec - w_new).norm() / (w_new.norm() + 1e-8))
                metrics_per_matrix[pfx] = {"mode": "rtne", "alpha": alpha, "rel_delta": round(rel_delta, 6), "requant_err": round(requant_err, 6)}
                updated[f"{pfx}.weight_packed"] = new_p
                updated[f"{pfx}.weight_scale"] = new_s
                updated[f"{pfx}.weight_offset"] = new_o

    handles.clear()

    # Atomic staging write + SHA-256 verification manifest
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}-", dir=out_dir.parent))
    manifest = {
        "schema_version": 1,
        "format": "fractional_q4",
        "group_size": group_size,
        "fold_post_norms": fold_post_norms,
        "delta_offset": delta_offset,
        "norm_preserving": norm_preserving,
        "layers": sorted(layers),
        "modules": sorted(modules),
        "selected_tensors": sorted(updated.keys()),
        "matrix_metrics": metrics_per_matrix,
        "shards": {},
        "changed_tensor_count": 0,
        "untouched_tensor_count": 0,
    }
    try:
        for item in model_dir.iterdir():
            if item.is_file() and not item.name.endswith(".safetensors"):
                shutil.copy2(item, staging / item.name)

        shards_to_edit = {wmap[k] for k in updated}
        for sh in sorted(set(wmap.values())):
            src_sh = model_dir / sh
            dst_sh = staging / sh
            before_sha = sha256(src_sh)
            if sh not in shards_to_edit:
                shutil.copy2(src_sh, dst_sh)
                with safe_open(str(src_sh), framework="pt", device="cpu") as f:
                    manifest["untouched_tensor_count"] += len(f.keys())
                manifest["shards"][sh] = {"before_sha256": before_sha, "after_sha256": before_sha, "modified": False}
            else:
                sd = {}
                with safe_open(str(src_sh), framework="pt", device="cpu") as f:
                    meta = f.metadata() or {}
                    for k in f.keys():
                        if k in updated:
                            sd[k] = updated[k]
                            if tensor_sha256(f.get_tensor(k)) != tensor_sha256(updated[k]):
                                manifest["changed_tensor_count"] += 1
                            else:
                                manifest["untouched_tensor_count"] += 1
                        else:
                            sd[k] = f.get_tensor(k)
                            manifest["untouched_tensor_count"] += 1
                save_file(sd, str(dst_sh), metadata=meta)
                manifest["shards"][sh] = {"before_sha256": before_sha, "after_sha256": sha256(dst_sh), "modified": True}

        (staging / "edit-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(out_dir)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    return manifest


def verify_fractional_q4_candidate(base_dir: Path, candidate_dir: Path) -> dict:
    """Independently verify that only selected tensors changed and all other shards/tensors match bit-for-bit."""
    manifest = json.loads((candidate_dir / "edit-manifest.json").read_text(encoding="utf-8"))
    selected = set(manifest["selected_tensors"])
    base_map = load_weight_map(base_dir)
    cand_map = load_weight_map(candidate_dir)
    if base_map != cand_map:
        raise ValueError("weight_map differs between base and candidate")

    changed, untouched = [], 0
    for sh, rec in manifest["shards"].items():
        if sha256(base_dir / sh) != rec["before_sha256"] or sha256(candidate_dir / sh) != rec["after_sha256"]:
            raise ValueError(f"shard SHA-256 mismatch: {sh}")
        if not rec["modified"]:
            if rec["before_sha256"] != rec["after_sha256"]:
                raise ValueError(f"unmodified shard hash changed: {sh}")
            with safe_open(str(base_dir / sh), framework="pt", device="cpu") as fb:
                untouched += len(fb.keys())
            continue
        with safe_open(str(base_dir / sh), framework="pt", device="cpu") as fb, \
             safe_open(str(candidate_dir / sh), framework="pt", device="cpu") as fa:
            for k in fb.keys():
                bh = tensor_sha256(fb.get_tensor(k))
                ah = tensor_sha256(fa.get_tensor(k))
                if bh != ah:
                    if k not in selected:
                        raise ValueError(f"unselected tensor modified: {k}")
                    changed.append(k)
                else:
                    untouched += 1
    return {"verified": True, "changed_tensors": len(changed), "untouched_tensors": untouched}


def demo_rdqa_fold() -> dict:
    """Deterministic small CPU example with a dense update far below one Q4 bin."""
    gen = torch.Generator().manual_seed(43)
    n, k, rank = 1024, 256, 32
    codes = torch.randint(16, (n, k), generator=gen, dtype=torch.uint8)
    scale = (0.0022 + 0.0004 * torch.rand(n, 1, generator=gen)).half()
    offset = (-7.5 + 0.2 * torch.randn(n, 1, generator=gen)).half()
    gain = torch.linspace(-1.25, 1.25, n).exp()
    b = torch.randn(n, rank, generator=gen)
    a = torch.randn(rank, k, generator=gen)
    factor = 0.92 * 2.0
    a *= 3.2e-5 / (factor * (b @ a).abs().median())
    _, _, _, stats = rdqa_fold_fractional_q4(codes, scale, offset, gain, a, b, 2.0)
    return {
        "demo": "rdqa_fold", "fixture": "synthetic CPU", "shape": [n, k], "group_size": 256,
        "median_abs_delta": float((factor * (b @ a)).abs().median()),
        "median_scale": float(scale.float().median()), **stats,
    }


def demo_q4_so_grad() -> dict:
    """Check the STE chain rule and round-trip one update through safetensors in memory."""
    gen = torch.Generator().manual_seed(47)
    codes = torch.randint(16, (4, 512), generator=gen, dtype=torch.uint8)
    packed = codes[:, ::2] | (codes[:, 1::2] << 4)
    sc = (0.0022 + 0.0004 * torch.rand(4, 2, generator=gen)).half()
    off = (-7.5 + 0.2 * torch.randn(4, 2, generator=gen)).half()
    x = torch.randn(5, 512, generator=gen, dtype=torch.float64)
    dy = torch.randn(5, 4, generator=gen, dtype=torch.float64)
    us, uo = (torch.zeros_like(sc, dtype=torch.float32, requires_grad=True) for _ in range(2))
    s, o = q4_scale_offset_reparam(sc, off, us, uo)
    # Use rounded values on the forward pass, identity derivative on the backward pass.
    s_ste, o_ste = ((v + (v.half().float() - v).detach()).double() for v in (s, o))
    w = (codes + o_ste.repeat_interleave(256, 1)) * s_ste.repeat_interleave(256, 1)
    ref_s, ref_o, ref_us, ref_uo = torch.autograd.grad(x @ w.T, (s_ste, o_ste, us, uo), dy)
    ds, do = q4_scale_offset_gradients(x, dy, codes, sc, off)
    grad_err = max(float((ds - ref_s).abs().max()), float((do - ref_o).abs().max()))
    dus, duo = ds * sc, do
    ste_err = max(float((dus - ref_us).abs().max()), float((duo - ref_uo).abs().max()))

    new_s, new_o = q4_scale_offset_reparam(sc, off, -0.01 * dus.float(), -0.05 * duo.float())
    values = {"weight_packed": packed, "weight_scale": new_s.half(), "weight_offset": new_o.half()}
    restored = load(save(values))
    exact = all(torch.equal(t.view(torch.uint8), restored[k].view(torch.uint8)) for k, t in values.items())
    forward = (codes + new_o.half().float().repeat_interleave(256, 1)) * new_s.half().float().repeat_interleave(256, 1)
    deployed = dequantize_fractional_q4(restored["weight_packed"], restored["weight_scale"], restored["weight_offset"])
    fold_err = float((forward - deployed).abs().max())
    changed_s, changed_o = int((sc != values["weight_scale"]).sum()), int((off != values["weight_offset"]).sum())
    if not (grad_err < 1e-5 and ste_err < 1e-5 and exact and fold_err == 0 and changed_s and changed_o):
        raise RuntimeError("Q4-SO-FT gradient or FP16 deployment check failed")
    return {
        "demo": "q4_scale_offset", "fixture": "synthetic CPU", "max_abs_gradient_error": grad_err,
        "max_abs_ste_gradient_error": ste_err, "scales_updated": changed_s, "offsets_updated": changed_o,
        "safetensors_bit_exact": exact, "max_abs_folding_error": fold_err,
        "packed_bytes_changed": int((restored["weight_packed"] != packed).sum()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    demos = ap.add_mutually_exclusive_group()
    demos.add_argument("--demo-rdqa-fold", action="store_true", help="CPU RTNE vs RDQA-Fold retention and orthogonal error")
    demos.add_argument("--demo-q4-so-grad", action="store_true", help="CPU Q4-SO-FT gradients and bit-exact FP16 deployment")
    sub = ap.add_subparsers(dest="cmd")
    p_app = sub.add_parser("apply", help="Apply selective post-norm-folded surgery to fractional_q4 checkpoint")
    p_app.add_argument("--model", type=Path, required=True)
    p_app.add_argument("--direction", type=Path, required=True)
    p_app.add_argument("--layers", required=True, help="e.g. 14-35")
    p_app.add_argument("--modules", default="o_proj,down_proj")
    p_app.add_argument("--alpha", type=float, default=1.0)
    p_app.add_argument("--delta-offset", type=float, default=1.0, help="1.0 for Gemma/Muse-Glimmer delta norms, 0.0 for OLMo2")
    p_app.add_argument("--no-fold-post-norms", action="store_true")
    p_app.add_argument("--no-norm-preserving", action="store_true")
    p_app.add_argument("--no-dqa", action="store_true", help="Fallback to RTNE re-quantization instead of Lagrange-optimal DQA")
    p_app.add_argument("--group-size", type=int, default=256)
    p_app.add_argument("--output", type=Path, required=True)

    p_ver = sub.add_parser("verify", help="Verify bit-exact preservation of untouched tensors and shards")
    p_ver.add_argument("--base", type=Path, required=True)
    p_ver.add_argument("--candidate", type=Path, required=True)

    args = ap.parse_args(argv)
    if args.demo_rdqa_fold or args.demo_q4_so_grad:
        if args.cmd:
            ap.error("run a demo separately from apply or verify")
        print(json.dumps(demo_rdqa_fold() if args.demo_rdqa_fold else demo_q4_so_grad(), indent=2))
        return 0
    if not args.cmd:
        ap.error("choose apply, verify, --demo-rdqa-fold or --demo-q4-so-grad")
    if args.cmd == "verify":
        print(json.dumps(verify_fractional_q4_candidate(args.base, args.candidate), indent=2))
        return 0

    raw = torch.load(args.direction, map_location="cpu", weights_only=True)
    dirs = {int(k): v for k, v in raw.items()} if isinstance(raw, dict) else raw
    res = apply_fractional_q4_surgery(
        args.model,
        args.output,
        parse_layers(args.layers),
        args.modules.split(","),
        dirs,
        layer_alphas=args.alpha,
        fold_post_norms=not args.no_fold_post_norms,
        delta_offset=args.delta_offset,
        norm_preserving=not args.no_norm_preserving,
        use_dqa=not args.no_dqa,
        group_size=args.group_size,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
