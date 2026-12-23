"""Resumable Muse GPU benchmarks. The CPU tests inject a deterministic backend."""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import statistics
import struct
import sys
import time
from dataclasses import asdict, dataclass, replace
from operator import index
from pathlib import Path
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    sys.dont_write_bytecode = True

if __package__:
    from . import checks, datasets as ds
else:
    import checks
    import datasets as ds

DRAFT = ds.ROOT / "Muse-Glimmer-1.5-30B-INT4-assistant"
QUALITY = {
    "gpqa": ("correct", "gpqa_accuracy_pct"),
    "osworld": ("valid_action", "osworld_valid_action_pct"),
    "osworld_v2": ("valid_action", "osworld_v2_valid_action_pct"),
    "coding": ("passed", "coding_pass_pct"),
}


@dataclass(frozen=True)
class Policy:
    budget: int
    linear_only: bool = False
    max_graft: int = 0
    hot: str | None = None
    tau: float = 2.0
    max_branch: int = 8
    use_tip_graft: bool = False
    tip_max_len: int = 16
    tip_gap_thresh: float = 5.0
    long_ctx_threshold: int | None = None
    long_ctx_budget: int = 16
    tau_high_conf: float | None = None
    gap_lo: float | None = None
    gap_hi: float | None = None
    tip_min_depth: int | None = None
    tip_max_candidates: int | None = None
    use_gpu_tip31: bool = False


V5 = Policy(32, tau=2.0, tau_high_conf=1.25, gap_lo=2.5, gap_hi=5.0, max_branch=6,
            use_tip_graft=True, tip_max_len=16, tip_gap_thresh=0.0, tip_min_depth=15,
            tip_max_candidates=2, long_ctx_threshold=None)
V5_OPT = Policy(32, tau=2.0, tau_high_conf=1.35, gap_lo=4.5, gap_hi=8.5, max_branch=8,
                use_tip_graft=True, tip_max_len=16, tip_gap_thresh=0.0, tip_min_depth=15,
                tip_max_candidates=2, long_ctx_threshold=65536, long_ctx_budget=16)


POLICIES = {
    "m1": Policy(1, linear_only=True, max_branch=1),
    "linear_m16": Policy(16, linear_only=True, max_branch=1),
    "tree_m16": Policy(16),
    "tree_m24": Policy(24),
    "tree_m32": Policy(32),
    "tree_m32_graft": Policy(32, max_graft=6),
    "tree_m32_tip31": Policy(32, use_tip_graft=True, tip_max_len=16, tip_gap_thresh=5.0, long_ctx_threshold=65536, long_ctx_budget=16),
    "tree_m32_tip31_graft": Policy(32, max_graft=6, use_tip_graft=True, tip_max_len=16, tip_gap_thresh=5.0, long_ctx_threshold=65536, long_ctx_budget=16),
    "tree_m32_hot65k": Policy(32, hot="65k"),
    "tree_m32_hot32k": Policy(32, hot="32k"),
    "tree_m32_v5": V5,
    "tree_m32_v5_d12": replace(V5, tip_min_depth=12),
    "tree_m32_v5_b8": replace(V5, max_branch=8),
    "tree_m32_v5_opt": V5_OPT,
    "tree_m32_v5_gpu": replace(V5_OPT, use_gpu_tip31=True),
}


def _accepts(parameters, key):
    if key in parameters:
        return parameters[key].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                        inspect.Parameter.KEYWORD_ONLY)
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())


def _verifier_options(verifier, bf16_window):
    if _accepts(inspect.signature(verifier).parameters, "bf16_window"):
        return {"bf16_window": bf16_window}
    return {}


def _set_warps(extension, requested):
    setter = getattr(extension, "set_imma_small_n_warps", None)
    if requested is not None and callable(setter):
        setter(requested)
        return requested
    return None


def _options(policy, decoder, draft_engine, hot_ids=None):
    """Support legacy constructors without silently downgrading requested features."""
    names = inspect.signature(decoder).parameters
    opts = dict(budget=policy.budget, linear_only=policy.linear_only,
                max_branch=policy.max_branch, tau=policy.tau)
    draft_opts = {}
    if policy.max_graft:
        if "max_graft" in names:
            opts["max_graft"] = policy.max_graft
        elif "use_ngram_graft" not in names:
            raise ValueError("This DFlash2SpeculativeDecoder does not support grafting")
        if "use_ngram_graft" in names:
            opts["use_ngram_graft"] = True
    if policy.use_tip_graft or policy.use_gpu_tip31:
        features = ["tip_max_len", "tip_gap_thresh"]
        if policy.use_gpu_tip31:
            features.insert(0, "use_gpu_tip31")
        else:
            features.insert(0, "use_tip_graft")
        if policy.tau_high_conf is not None:
            features.extend(("tau_high_conf", "gap_lo", "gap_hi", "tip_min_depth", "tip_max_candidates"))
            if _accepts(names, "long_ctx_threshold"):
                features.append("long_ctx_threshold")  # explicitly disable a decoder's fallback
        if policy.long_ctx_threshold is not None:
            features.extend(("long_ctx_threshold", "long_ctx_budget"))
        for key in features:
            if not _accepts(names, key):
                raise ValueError(f"This DFlash2SpeculativeDecoder does not support {key}")
            opts[key] = getattr(policy, key)
    if policy.hot:
        if "hot_vocab_ids" in names:
            opts["hot_vocab_ids"] = hot_ids
        elif "draft_engine" in names and "hot_vocab_ids" in inspect.signature(draft_engine).parameters:
            draft_opts["hot_vocab_ids"] = hot_ids
        else:
            raise ValueError("This DFlash2 build does not support hot_vocab_ids")
    return opts, draft_opts


class GPUBackend:
    """Only constructed on a real run. One target, one shared KV pool and at most one draft."""

    name = "gpu"

    def __init__(self, args):
        if os.environ.get("CUDA_VISIBLE_DEVICES", "visible").strip() in ("", "-1"):
            raise RuntimeError("GPU benchmark disabled by CUDA_VISIBLE_DEVICES. Use test_suite_cpu.py for CPU.")
        sys.path.insert(0, str(ds.ROOT))
        import torch
        from muse_w4a8_engine import MuseGlimmerW4A8Engine
        from fast_muse_262k import DFLASH2_TAPS, MuseGlimmer262KSpecEngine
        from fast_muse_262k.layout import NATIVE_M

        self.torch = torch
        self.limit = args.max_seq_len
        self.decoder = None
        widths = {1}
        if any(name != "m1" for name in args.policies):
            from dflash2_muse import DFlash2Engine, DFlash2SpeculativeDecoder
            from dflash2_muse import dflash2_engine

            self.decoder_class = DFlash2SpeculativeDecoder
            self.draft_class = DFlash2Engine
            native = set(NATIVE_M).intersection(getattr(dflash2_engine, "NATIVE_M", (1, 8, 12, 16)))
            for name in args.policies:
                policy = POLICIES[name]
                if policy.budget not in native:
                    raise ValueError(f"{name} requires an upgraded verifier and drafter. Available M: {sorted(native)}")
                _options(policy, self.decoder_class, self.draft_class)
                widths.add(policy.budget)
                if policy.long_ctx_threshold is not None:
                    if policy.long_ctx_budget not in native:
                        raise ValueError(f"{name} long_ctx_budget requires native width {policy.long_ctx_budget}")
                    widths.add(policy.long_ctx_budget)
        verifier_opts = _verifier_options(MuseGlimmer262KSpecEngine, args.bf16_window)
        warps = None
        if args.imma_small_n_warps is not None:
            try:
                from fast_muse_262k import muse_262k_cuda
            except ImportError:
                try:
                    import muse_262k_cuda
                except ModuleNotFoundError as err:
                    if err.name != "muse_262k_cuda":
                        raise
                    muse_262k_cuda = None
            warps = _set_warps(muse_262k_cuda, args.imma_small_n_warps)
        self.target = MuseGlimmerW4A8Engine(str(ds.MODEL))
        self.spec = MuseGlimmer262KSpecEngine(
            self.target, max_seq_len=self.limit, taps=DFLASH2_TAPS, save_logits=False,
            supported_m=tuple(sorted(widths)), **verifier_opts)
        self.spec.capture_graphs(tuple(sorted(widths)))
        self.info = dict(device=torch.cuda.get_device_name(self.spec.device), torch=str(torch.__version__),
                         cuda=torch.version.cuda, supported_m=sorted(widths),
                         bf16_window=verifier_opts.get("bf16_window"), imma_small_n_warps=warps)

    def prepare(self, name):
        if self.decoder is not None:
            self.decoder = None
            gc.collect()
            self.torch.cuda.empty_cache()
        if name == "m1":
            return
        policy = POLICIES[name]
        hot = None
        if policy.hot:
            if __package__:
                from .build_hot_vocab import load_table
            else:
                from build_hot_vocab import load_table
            hot = load_table(policy.hot)
        opts, draft_opts = _options(policy, self.decoder_class, self.draft_class, hot)
        if draft_opts:
            opts["draft_engine"] = self.draft_class(self.target, DRAFT, **draft_opts)
        self.decoder = self.decoder_class(
            self.target, DRAFT, max_seq_len=self.limit, spec_engine=self.spec, **opts)
        self.decoder.capture_graphs()

    def generate(self, prompt_ids, *, max_new_tokens, eos_ids):
        if self.decoder is not None:
            return self.decoder.generate(prompt_ids, max_new_tokens=max_new_tokens,
                                         eos_ids=eos_ids, chunk_size=1024)
        # Exact serial target baseline, same timing boundaries as DFlash.generate.
        spec, cuda = self.spec, self.torch.cuda
        with self.torch.inference_mode(), cuda.device(spec.device):
            stream = cuda.current_stream(spec.device)
            stream.synchronize()
            cuda.reset_peak_memory_stats(spec.device)
            start = time.perf_counter()
            seed, _ = spec.prefill_chunked(prompt_ids, chunk_size=1024)
            stream.synchronize()
            middle = time.perf_counter()
            ids = [index(seed)]
            while len(ids) < max_new_tokens and ids[-1] not in eos_ids and spec.position < self.limit:
                ids.append(spec.step_m1(ids[-1]))
            stream.synchronize()
            end = time.perf_counter()
            peak = cuda.max_memory_allocated(spec.device) / (1 << 30)
        reason = "eos" if ids[-1] in eos_ids else ("length" if len(ids) == max_new_tokens else "capacity")
        return ids, dict(prefill_ms=(middle - start) * 1000, decode_ms=(end - middle) * 1000,
                         peak_vram_gib=peak, cycles=len(ids) - 1, finish_reason=reason)


def token_digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def decode(backend, case, prompt_ids):
    ids, stats = backend.generate(prompt_ids, max_new_tokens=case.max_new_tokens, eos_ids=case.eos_ids)
    ids = list(map(index, ids))
    if (not ids or len(ids) > case.max_new_tokens or min(ids) < 0 or max(ids) >= ds.VOCAB
            or any(t in case.eos_ids for t in ids[:-1])):
        raise ValueError("Decoder returned invalid generated token IDs or continued past EOS")
    return ids, stats


def sample(case, tok, prompt_ids, ids, stats, reference):
    n = len(ids) - 1  # the prefill seed is generated, but never timed as decode
    cycles = index(stats["cycles"])
    ms, prefill, peak = (float(stats[k]) for k in ("decode_ms", "prefill_ms", "peak_vram_gib"))
    if (not all(math.isfinite(x) and x >= 0 for x in (ms, prefill, peak))
            or not 0 <= cycles <= n or (n and (not ms or not cycles))
            or stats.get("decode_tokens", n) != n or stats.get("generated_tokens", n + 1) != n + 1):
        raise ValueError("Inconsistent decoder timings or token counts")
    match = None if reference is None else ids == reference
    first_diff = None
    if match is False:
        first_diff = next((i for i, (a, b) in enumerate(zip(ids, reference)) if a != b),
                          min(len(ids), len(reference)))
    row = dict(
        id=case.id, reasoning_effort=case.effort, max_new_tokens=case.max_new_tokens,
        prompt_tokens=len(prompt_ids), prompt_sha256=token_digest(prompt_ids),
        token_ids_sha256=token_digest(ids), finish_reason=stats["finish_reason"],
        generated_tokens=len(ids), decode_tokens=n, decode_ms=ms, decode_sec=ms / 1000,
        cycles=cycles, tok_per_s=1000 * n / ms if ms else 0.,
        mean_emitted=n / cycles if cycles else 0., ms_per_cycle=ms / cycles if cycles else 0.,
        prefill_ms=prefill, peak_vram_gib=peak, exact_m1=match,
        exact_m1_match_rate=None if match is None else float(match), first_diff_index=first_diff,
        m1_token_ids_sha256=None if reference is None else token_digest(reference))
    row.update(checks.score(case, tok, ids))
    row["clean_eom_rate"] = float(row["has_clean_eom"])
    if case.suite in QUALITY:
        key, metric = QUALITY[case.suite]
        row[metric] = 100. * row[key]
    return row


def aggregate(suite, rows):
    if not rows:
        return {}
    tokens = sum(r["decode_tokens"] for r in rows)
    seconds = math.fsum(r["decode_sec"] for r in rows)
    cycles = sum(r["cycles"] for r in rows)
    rates = [r["tok_per_s"] for r in rows]
    exact = [r["exact_m1"] for r in rows if r["exact_m1"] is not None]
    weighted = tokens / seconds if seconds else 0.
    result = dict(count=len(rows), total_decode_tokens=tokens, total_decode_sec=seconds,
                  cycles=cycles, tok_per_s=weighted, weighted_tok_per_s=weighted,
                  mean_tok_per_s=statistics.fmean(rates), median_tok_per_s=statistics.median(rates),
                  mean_emitted=tokens / cycles if cycles else 0.,
                  ms_per_cycle=seconds * 1000 / cycles if cycles else 0.,
                  prefill_ms=statistics.fmean(r["prefill_ms"] for r in rows),
                  peak_vram_gib=max(r["peak_vram_gib"] for r in rows),
                  exact_m1_checked=len(exact), exact_m1_matches=sum(exact),
                  exact_m1_match_rate=statistics.fmean(exact) if exact else None,
                  clean_eom_rate=statistics.fmean(r["has_clean_eom"] for r in rows))
    if suite in QUALITY:
        key, metric = QUALITY[suite]
        result["passed_count"] = sum(r[key] for r in rows)
        result[metric] = 100 * result["passed_count"] / len(rows)
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suites", default="coding,gpqa,osworld,workloads")
    p.add_argument("--gpqa-n", type=int, default=25)
    p.add_argument("--osworld-n", type=int, default=12)
    p.add_argument("--osworld-v2-n", type=int, default=36, help="1..108 local OSWorld V2 cases")
    p.add_argument("--coding-n", type=int, default=12)
    p.add_argument("--policies", default="m1,tree_m16", help="Comma-separated: " + ",".join(POLICIES))
    p.add_argument("--max-seq-len", type=int, choices=(4096, 262144, 524288), default=262144)
    p.add_argument("--bf16-window", type=int, default=8192)
    p.add_argument("--imma-small-n-warps", type=int, choices=(1, 2, 4))
    p.add_argument("--verify-exact-m1", type=int, default=0, metavar="N")
    p.add_argument("--output", type=Path, default=ds.HERE / "results.json",
                   help="Atomically checkpoint after each prompt. Same arguments resume a prior file.")
    args = p.parse_args(argv)
    for key, allowed in (("suites", ds.SUITES), ("policies", POLICIES)):
        values = [x.strip() for x in getattr(args, key).split(",")]
        if len(values) != len(set(values)) or any(v not in allowed for v in values):
            p.error(f"--{key} must contain distinct names from {','.join(allowed)}")
        setattr(args, key, values)
    for name, max_n in (("gpqa", 100), ("osworld", 24), ("osworld_v2", 108), ("coding", 12)):
        if not 1 <= getattr(args, name + "_n") <= max_n:
            p.error(f"--{name.replace('_', '-')}-n must be in 1..{max_n}")
    if args.bf16_window < 0:
        p.error("--bf16-window must be nonnegative")
    if args.verify_exact_m1 < 0:
        p.error("--verify-exact-m1 must be nonnegative")
    return args


def _configuration(args, mode, plan):
    # Include executable dependencies and input bytes. Large weight shards are
    # identified by their index plus size/mtime, avoiding a multi-GB read on resume.
    inputs = [Path(__file__), ds.HERE / "datasets.py", ds.HERE / "checks.py",
              ds.HERE / "python_worker.py", ds.DATA / "manifest.json",
              *(ds.MODEL / n for n in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"))]
    shards = {}
    if "osworld_v2" in plan:
        inputs.extend([ds.OSWORLD_V2_SUMMARY, ds.OSWORLD_V2_LOCAL / "osworld_v2_tasks.json"])
    if mode == "gpu":
        inputs.append(ds.ROOT / "muse_w4a8_engine.py")
        for folder, files in (("fast_muse_262k", ("layout.py", "prefill.py", "long_spec_engine.py")),
                              ("dflash2_muse", ("dflash2_engine.py",))):
            where = ds.ROOT / folder
            inputs.extend(where / name for name in files)
            inputs.extend(where.glob("*.pyd"))
        for model in (ds.MODEL, DRAFT):
            inputs.extend(model / name for name in ("config.json", "model.safetensors.index.json"))
            for shard in model.glob("*.safetensors"):
                stat = shard.stat()
                shards[shard.relative_to(ds.ROOT).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    for name in args.policies:
        if label := POLICIES[name].hot:
            inputs.append(ds.HERE / f"hot_vocab_{label}.pt")
    return dict(backend=mode, model=ds.MODEL.name, draft=DRAFT.name,
                suites={s: len(entries) for s, entries in plan.items()},
                policies={name: asdict(POLICIES[name]) for name in args.policies},
                max_seq_len=args.max_seq_len, verify_exact_m1=args.verify_exact_m1,
                bf16_window=args.bf16_window, imma_small_n_warps=args.imma_small_n_warps,
                sha256={p.resolve().relative_to(ds.ROOT).as_posix(): ds.sha256(p) for p in inputs},
                weight_files_size_mtime_ns=shards)


def _save(path, report):
    raw = (json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _resume(path, config, plan):
    if not path.exists():
        results = {s: {p: dict(samples=[], aggregate={}) for p in config["policies"]} for s in plan}
        return dict(schema_version=1, config=config, complete=False, results=results)
    report = json.loads(path.read_bytes())
    if report.get("schema_version") != 1 or report.get("config") != config:
        raise ValueError(f"Inputs, code or arguments differ from {path}. Use a new --output.")
    for suite, entries in plan.items():
        for policy in config["policies"]:
            group = report["results"][suite][policy]
            rows = group["samples"]
            if len(rows) > len(entries):
                raise ValueError("Unexpected extra samples in results")
            for i, row in enumerate(rows):
                case, ids = entries[i]
                if (row["id"] != case.id or row["prompt_sha256"] != token_digest(ids)
                        or (row["exact_m1"] is not None) != (i < config["verify_exact_m1"])):
                    raise ValueError(f"Unexpected existing results at {suite}/{policy}/{i}")
            group["aggregate"] = aggregate(suite, rows)
    return report


def _checkpoint_path(output, plan):
    """Only aggregated V2 results may leave the ignored directory."""
    resolved = output.resolve()
    if "osworld_v2" not in plan or resolved.is_relative_to(ds.OSWORLD_V2_LOCAL.resolve()):
        return output
    key = hashlib.sha256(os.fsencode(os.path.normcase(resolved))).hexdigest()
    return ds.OSWORLD_V2_LOCAL / "checkpoints" / (key + ".json")


def _save_results(output, checkpoint, report):
    _save(checkpoint, report)
    if checkpoint == output:
        return
    results = report["results"].copy()
    results["osworld_v2"] = {name: dict(samples=[], aggregate=group["aggregate"], samples_private=True)
                             for name, group in results["osworld_v2"].items()}
    _save(output, dict(report, results=results))


def run(args, backend=None):
    subsets = {s: ds.cases(s)[:getattr(args, s + "_n", None)] for s in args.suites}
    tok = ds.MuseTokenizer()
    plan = {}
    for suite, subset in subsets.items():
        plan[suite] = [(case, case.encode(tok)) for case in subset]
        if any(len(ids) + c.max_new_tokens - 1 > args.max_seq_len for c, ids in plan[suite]):
            raise ValueError(f"Insufficient --max-seq-len for {suite} with its full generation budget")
    mode = "gpu" if backend is None else backend.name
    config = _configuration(args, mode, plan)
    checkpoint = _checkpoint_path(args.output, plan)
    if checkpoint != args.output and args.output.exists():
        if not checkpoint.exists():
            raise ValueError("Missing private V2 checkpoint. Use a new --output.")
        if json.loads(args.output.read_bytes()).get("config") != config:
            raise ValueError("Inputs, code or arguments differ from the public report. Use a new --output.")
    report = _resume(checkpoint, config, plan)
    results = report["results"]
    pending = {
        policy: [(s, i, *entries[i]) for s, entries in plan.items()
                 for i in range(len(results[s][policy]["samples"]), len(entries))]
        for policy in args.policies
    }
    if not any(pending.values()):
        if not report["complete"] or checkpoint != args.output:
            report["complete"] = True
            _save_results(args.output, checkpoint, report)
        return report
    if backend is None:
        backend = GPUBackend(args)
    if "runtime" in report and report["runtime"] != backend.info:
        raise ValueError("Cannot resume on a different runtime")
    report.update(runtime=backend.info, complete=False)
    _save_results(args.output, checkpoint, report)

    # Only in-memory references. Never persist private text or generated ID arrays.
    references = {}
    if args.verify_exact_m1:
        needed = {(s, i) for todo in pending.values() for s, i, _, _ in todo if i < args.verify_exact_m1}
        if needed:
            backend.prepare("m1")
            for s, i in sorted(needed):
                case, ids = plan[s][i]
                print(f"Reference M=1 {s} {i+1}/{min(len(plan[s]), args.verify_exact_m1)}", flush=True)
                references[s, i] = decode(backend, case, ids)[0]
    for policy, todo in pending.items():
        if not todo:
            continue
        backend.prepare(policy)
        for s, i, case, prompt in todo:
            ids, stats = decode(backend, case, prompt)
            row = sample(case, tok, prompt, ids, stats, references.get((s, i)))
            group = results[s][policy]
            group["samples"].append(row)
            group["aggregate"] = aggregate(s, group["samples"])
            _save_results(args.output, checkpoint, report)
            print(f"{policy} {s} {i+1}/{len(plan[s])} {row['tok_per_s']:.2f} tok/s "
                  f"exact_m1={row['exact_m1']}", flush=True)
    report["complete"] = True
    _save_results(args.output, checkpoint, report)
    return report


def main(argv=None, *, backend=None):
    report = run(parse_args(argv), backend)
    mismatch = False
    for suite, groups in report["results"].items():
        for policy, group in groups.items():
            stats = group["aggregate"]
            mismatch |= stats["exact_m1_checked"] != stats["exact_m1_matches"]
            quality = ""
            if suite == "osworld_v2":
                metric = QUALITY[suite][1]
                quality = f", {metric}={stats[metric]:.2f}"
            print(f"{suite}/{policy}: {stats['weighted_tok_per_s']:.2f} weighted tok/s, "
                  f"M=1 matches {stats['exact_m1_matches']}/{stats['exact_m1_checked']}{quality}")
    return int(mismatch)


if __name__ == "__main__":
    raise SystemExit(main())
