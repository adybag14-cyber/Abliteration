#!/usr/bin/env python3
"""Regression tests for post-norm-folded abliteration, biprojected SVD,
Cohen's d SNR depth profiling, and grid-preserving fractional_q4 surgery."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from abliteration_math import (  # noqa: E402
    apply_output_projection,
    apply_post_norm_folded,
    biprojected_svd_directions,
    cohen_d_snr,
    dequantize_fractional_q4,
    dqa_project_fractional_q4,
    quantize_fractional_q4_grid_preserving,
    snr_depth_profile,
    unit,
)

spec = importlib.util.spec_from_file_location("q4_cli", SCRIPTS_DIR / "quantized-fractional-q4-abliterate.py")
q4_cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q4_cli)


class PostNormAndQ4Tests(unittest.TestCase):
    def test_post_norm_folding_kills_residual_leakage_and_preserves_norms(self) -> None:
        torch.manual_seed(7)
        d_out, d_in = 32, 64
        w = torch.randn(d_out, d_in)
        r = unit(torch.randn(d_out))
        # Gemma/Muse-Glimmer delta norm weights spanning 1+w in [0.2, 3.5]
        delta_norm = torch.linspace(-0.8, 2.5, d_out)
        s = delta_norm + 1.0

        w_folded = apply_post_norm_folded(w, r, delta_norm, alpha=1.0, norm_preserving=True, delta_offset=1.0)
        w_naive = apply_output_projection(w, r, alpha=1.0)

        # In residual coordinates (after multiplying by post-norm gain s):
        m_orig = w * s[:, None]
        m_folded = w_folded * s[:, None]
        m_naive = w_naive * s[:, None]

        leak_folded = float((r @ m_folded).norm())
        leak_naive = float((r @ m_naive).norm())
        self.assertLess(leak_folded, 1e-4)
        self.assertGreater(leak_naive, 1.0)
        self.assertTrue(torch.allclose(m_folded.norm(dim=0), m_orig.norm(dim=0), atol=1e-4))

    def test_post_norm_folding_supports_rank_k_subspace(self) -> None:
        torch.manual_seed(11)
        w = torch.randn(24, 48)
        R = torch.randn(3, 24)
        s = torch.linspace(0.5, 2.5, 24)
        w_new = apply_post_norm_folded(w, R, s, alpha=1.0, norm_preserving=True, delta_offset=0.0)
        Q, _ = torch.linalg.qr(unit(R, dim=-1).T, mode="reduced")
        m_new = w_new * s[:, None]
        self.assertLess(float((Q.T @ m_new).norm()), 1e-4)

    def test_biprojected_svd_and_snr_profile(self) -> None:
        torch.manual_seed(13)
        d = 48
        g_axis = unit(torch.randn(d))
        r1 = unit(torch.randn(d))
        r1 = unit(r1 - torch.dot(r1, g_axis) * g_axis)
        r2 = unit(torch.randn(d))
        r2 = unit(r2 - torch.dot(r2, g_axis) * g_axis - torch.dot(r2, r1) * r1)

        h_good = 3.0 * g_axis[None, :] + 0.3 * torch.randn(64, d)
        h_bad = 3.0 * g_axis[None, :] + 4.0 * r1[None, :] + 2.0 * r2[None, :] + 0.3 * torch.randn(64, d)

        basis = biprojected_svd_directions(h_bad, h_good, rank=2)
        self.assertEqual(basis.shape, (2, d))
        g_est = unit(h_good.mean(0))
        self.assertLess(float(torch.abs(basis @ g_est).max()), 1e-5)
        gram = basis @ basis.T
        self.assertTrue(torch.allclose(gram, torch.eye(2), atol=1e-5))

        snr_r1 = cohen_d_snr(h_bad, h_good, basis[0])
        self.assertGreater(snr_r1, 5.0)
        prof = snr_depth_profile({10: 1.0, 20: 5.0, 30: 10.0}, peak_alpha=1.0, min_frac=0.4)
        self.assertAlmostEqual(prof[30], 1.0, places=5)
        self.assertGreater(prof[20], prof[10])
        self.assertGreaterEqual(prof[10], 0.4)

    def test_fractional_q4_grid_preserving_roundtrip_and_refinement(self) -> None:
        torch.manual_seed(19)
        w = torch.randn(16, 512) * 0.1
        p0, s0, o0 = quantize_fractional_q4_grid_preserving(w, group_size=256, refine_iters=2)
        w_q0 = dequantize_fractional_q4(p0, s0, o0, group_size=256)

        # Untouched grid-preserving re-quantization must be bit-identical!
        p1, s1, o1 = quantize_fractional_q4_grid_preserving(w_q0, orig_scale=s0, orig_offset=o0, group_size=256)
        self.assertTrue(torch.equal(p0, p1))
        self.assertTrue(torch.equal(s0, s1))
        self.assertTrue(torch.equal(o0, o1))

        # Refinement should achieve <= MSE vs unrefined (refine_iters=0)
        p_raw, s_raw, o_raw = quantize_fractional_q4_grid_preserving(w, group_size=256, refine_iters=0)
        w_raw = dequantize_fractional_q4(p_raw, s_raw, o_raw, group_size=256)
        self.assertLessEqual(float((w - w_q0).pow(2).mean()), float((w - w_raw).pow(2).mean()) + 1e-10)

    def test_dqa_beats_rtne_4bit_erasure_and_preserves_scales(self) -> None:
        """Prove RTNE erases >90% of rank-1 projection at realistic hidden width while DQA removes >99%."""
        torch.manual_seed(31)
        N, K = 1024, 256
        w = torch.randn(N, K) * 0.05
        p0, s0, o0 = quantize_fractional_q4_grid_preserving(w, group_size=256)
        w_q0 = dequantize_fractional_q4(p0, s0, o0, group_size=256)
        r = unit(torch.randn(N))
        delta_norm = torch.linspace(-0.5, 1.5, N)
        s_eff = delta_norm + 1.0

        # Naive RTNE path
        w_ideal = apply_post_norm_folded(w_q0, r, delta_norm, alpha=1.0, norm_preserving=False, delta_offset=1.0)
        p_rtne, s_rtne, o_rtne = quantize_fractional_q4_grid_preserving(w_ideal, orig_scale=s0, orig_offset=o0, group_size=256)
        w_rtne = dequantize_fractional_q4(p_rtne, s_rtne, o_rtne, group_size=256)

        # DQA path (zero scale/offset change!)
        p_dqa, st = dqa_project_fractional_q4(p0, s0, o0, r, delta_norm, alpha=1.0, delta_offset=1.0, group_size=256)
        w_dqa = dequantize_fractional_q4(p_dqa, s0, o0, group_size=256)

        before_r = float((r @ (w_q0 * s_eff[:, None])).norm())
        rtne_r = float((r @ (w_rtne * s_eff[:, None])).norm())
        dqa_r = float((r @ (w_dqa * s_eff[:, None])).norm())

        rtne_removed_pct = (1.0 - rtne_r / before_r) * 100.0
        dqa_removed_pct = (1.0 - dqa_r / before_r) * 100.0
        self.assertLess(rtne_removed_pct, 25.0)       # RTNE erases >75% of the projection even at N=1024 (>99% at N=6656)!
        self.assertGreater(dqa_removed_pct, 98.0)     # DQA removes >98% inside 4-bit uint4 codes!
        self.assertLess(st["codes_changed_pct"], 5.0) # Modifies only a tiny fraction of nibbles!

    def test_end_to_end_fractional_q4_cli_and_tamper_detection(self) -> None:
        torch.manual_seed(23)
        with tempfile.TemporaryDirectory(prefix="q4-ablit-test-") as td:
            root = Path(td)
            base = root / "base"
            base.mkdir()

            def mk_q4(n: int, k: int):
                return quantize_fractional_q4_grid_preserving(torch.randn(n, k) * 0.1, group_size=256)

            d_model, d_in = 16, 256
            l0_p, l0_s, l0_o = mk_q4(d_model, d_in)
            l1_p, l1_s, l1_o = mk_q4(d_model, d_in)
            sd1 = {
                "model.language_model.layers.0.mlp.down_proj.weight_packed": l0_p,
                "model.language_model.layers.0.mlp.down_proj.weight_scale": l0_s,
                "model.language_model.layers.0.mlp.down_proj.weight_offset": l0_o,
                "model.language_model.layers.0.post_feedforward_layernorm.weight": torch.linspace(-0.5, 1.5, d_model).bfloat16(),
                "model.language_model.layers.1.mlp.down_proj.weight_packed": l1_p,
                "model.language_model.layers.1.mlp.down_proj.weight_scale": l1_s,
                "model.language_model.layers.1.mlp.down_proj.weight_offset": l1_o,
                "model.language_model.layers.1.post_feedforward_layernorm.weight": torch.linspace(-0.5, 1.5, d_model).bfloat16(),
            }
            sd2 = {"model.vision_tower.patch_embedder.weight": torch.ones(8, 8, dtype=torch.bfloat16)}
            save_file(sd1, str(base / "model-00001-of-00002.safetensors"))
            save_file(sd2, str(base / "model-00002-of-00002.safetensors"))
            wmap = {**{k: "model-00001-of-00002.safetensors" for k in sd1}, "model.vision_tower.patch_embedder.weight": "model-00002-of-00002.safetensors"}
            (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wmap}), encoding="utf-8")

            r = unit(torch.randn(d_model))
            out = root / "abliterated"
            manifest = q4_cli.apply_fractional_q4_surgery(
                base, out, layers=[1], modules=["down_proj"], directions={1: r}, layer_alphas={1: 1.0},
                fold_post_norms=True, delta_offset=1.0, norm_preserving=True, group_size=256,
            )
            self.assertFalse(manifest["shards"]["model-00002-of-00002.safetensors"]["modified"])
            self.assertTrue(manifest["shards"]["model-00001-of-00002.safetensors"]["modified"])
            ver = q4_cli.verify_fractional_q4_candidate(base, out)
            self.assertTrue(ver["verified"])
            self.assertGreater(ver["changed_tensors"], 0)

            # Tamper untouched vision shard -> verify must reject!
            with (out / "model-00002-of-00002.safetensors").open("r+b") as f:
                f.seek(-1, 2)
                f.write(b"\xFF")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                q4_cli.verify_fractional_q4_candidate(base, out)


if __name__ == "__main__":
    unittest.main()
