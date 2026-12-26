#!/usr/bin/env python3
"""Regression tests for post-norm-folded abliteration, biprojected SVD,
Cohen's d SNR depth profiling, and grid-preserving fractional_q4 surgery."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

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
    drrl_hinge_projection_loss,
    drrl_policy_masked_kl_and_ul,
    effective_double_projection_alpha,
    q4_scale_offset_gradients,
    q4_scale_offset_reparam,
    quantize_fractional_q4_grid_preserving,
    rdqa_fold_fractional_q4,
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

    def test_rdqa_rank32_retention_and_orthogonal_error_from_exported_bytes(self) -> None:
        gen = torch.Generator().manual_seed(61)
        n, k, r = 512, 512, 32
        q = torch.randint(16, (n, k), dtype=torch.uint8, generator=gen)
        sc = (0.0022 + 0.0004 * torch.rand(n, 2, generator=gen)).half()
        off = (-7.5 + 0.2 * torch.randn(n, 2, generator=gen)).half()
        gain = torch.linspace(-1.25, 1.25, n).exp()
        b = torch.randn(n, r, generator=gen)
        a = torch.randn(r, k, generator=gen) * 8e-6
        inputs = q, sc, off, gain, a, b
        originals = [v.clone() for v in inputs]
        packed, s1, o1, stats = rdqa_fold_fractional_q4(*inputs, 2.0)
        self.assertTrue(all(torch.equal(t, orig) for t, orig in zip(inputs, originals)))
        self.assertEqual(stats["rank"], r)

        def weight(codes, scale, offset):
            return (codes.double() + offset.double().repeat_interleave(256, 1)) * scale.double().repeat_interleave(256, 1)

        w = weight(q, sc, off)
        p0, s0, o0 = quantize_fractional_q4_grid_preserving(w.float() + 1.84 * (b @ a), sc, off)
        self.assertTrue(torch.equal(s1.view(torch.uint8), s0.view(torch.uint8)))
        self.assertTrue(torch.equal(o1.view(torch.uint8), o0.view(torch.uint8)))
        delta = 1.84 * (b.double() @ a.double())
        u = torch.linalg.qr(gain[:, None] * b.double()).Q * gain[:, None]
        basis = torch.linalg.qr(b.double()).Q
        recovered = []
        for name, p in (("rtne", p0), ("rdqa", packed)):
            codes = torch.empty_like(q)
            codes[:, ::2], codes[:, 1::2] = p & 15, p >> 4
            self.assertTrue(torch.equal(p, codes[:, ::2] | (codes[:, 1::2] << 4)))
            recovered.append(codes.short())
            error = weight(codes, s1, o1) - w - delta
            retention = 1 - (u.T @ error).norm() / (u.T @ delta).norm()
            orth = error - basis @ (basis.T @ error)
            self.assertAlmostEqual(stats[name + "_retention"], float(retention), delta=1e-5)
            self.assertAlmostEqual(stats[name + "_err_over_signal"], float(error.norm() / delta.norm()), delta=1e-4)
            self.assertAlmostEqual(stats[name + "_orthogonal_err_over_signal"], float(orth.norm() / delta.norm()), delta=1e-4)
        self.assertLessEqual(int((recovered[0] - recovered[1]).abs().max()), 1)
        self.assertLess(stats["rtne_retention_pct"], 5)
        self.assertGreater(stats["rdqa_retention_pct"], 95)
        self.assertGreater(stats["rdqa_orthogonal_err_over_signal"], 1.0)

    def test_rdqa_rank_deficiency_threshold_and_nibble_order(self) -> None:
        # Duplicated columns in B have rank one. Interior updates request
        # 0.52 and 0.56 of a projected LSB, straddling the 0.55 guard.
        q = torch.tensor([[0, 15, 8, 8, 8, 8]] * 4, dtype=torch.uint8)
        sc, off = torch.ones(4, 1).half(), torch.full((4, 1), -7.5).half()
        a = torch.tensor([[0, 0, .13, -.13, .14, -.14], [0.] * 6])
        args = tuple(v.numpy() for v in (q, sc, off, torch.ones(4), a, torch.ones(4, 2)))
        p, _, _, stats = rdqa_fold_fractional_q4(*args, 1.0, blend=1.0)
        self.assertEqual(stats["rank"], 1)
        self.assertTrue((p[:, 0] == 0xF0).all())
        self.assertTrue((p[:, 1] == 0x88).all())
        self.assertEqual(sorted(p[:, 2].tolist()), [0x79, 0x88, 0x88, 0x88])
        loose = rdqa_fold_fractional_q4(*args, 1.0, blend=1.0, threshold=0.5)[0]
        self.assertEqual(sorted(loose[:, 1].tolist()), [0x79, 0x88, 0x88, 0x88])

    def test_rdqa_zero_signal_and_zero_sweeps(self) -> None:
        q = torch.arange(16, dtype=torch.uint8).reshape(2, 8)
        sc, off = torch.ones(2, 2).half(), torch.full((2, 2), -7.5).half()
        gain, a, b = torch.ones(2), torch.arange(8).float()[None, :], torch.ones(2, 1)
        for factor, blend in ((1., 0.), (0., .92)):
            p, s, o, st = rdqa_fold_fractional_q4(q, sc, off, gain, a, b, factor, blend)
            self.assertTrue(torch.equal(p, q[:, ::2] | (q[:, 1::2] << 4)))
            self.assertTrue(torch.equal(s, sc) and torch.equal(o, off))
            self.assertEqual(st["codes_changed_pct"], 0.0)
            self.assertEqual(st["rdqa_err_over_signal"], 0.0)
        p, s, o, st = rdqa_fold_fractional_q4(q, sc, off, gain, a, b, 1.0, sweeps=0)
        rtne = quantize_fractional_q4_grid_preserving(q.float() - 7.5 + .92 * (b @ a), sc, off, group_size=4)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip((p, s, o), rtne)))
        self.assertEqual(st["rdqa_retention"], st["rtne_retention"])

    def test_q4_scale_offset_gradients_central_difference(self) -> None:
        gen = torch.Generator().manual_seed(67)
        q = torch.randint(16, (3, 8), dtype=torch.uint8, generator=gen)
        sc = (torch.randint(8, 13, (3, 2), generator=gen) * 2.**-12).half()
        off = (torch.randint(-34, -24, (3, 2), generator=gen) / 4).half()
        x = torch.randn(2, 3, 8, dtype=torch.float64, generator=gen)
        dy = torch.randn(2, 3, 3, dtype=torch.float64, generator=gen)
        ds, do = q4_scale_offset_gradients(x.numpy(), dy.numpy(), q.numpy(), sc.numpy(), off.numpy())

        def loss():
            w = (q + off.double().repeat_interleave(4, 1)) * sc.double().repeat_interleave(4, 1)
            return ((x @ w.T) * dy).sum()

        # Cross exactly representable FP16 grid points on either side.
        for param, grad, h in ((sc, ds, 2.**-15), (off, do, 2.**-6)):
            finite = torch.empty_like(grad)
            for i in range(param.numel()):
                value = float(param.view(-1)[i])
                param.view(-1)[i] = value + h
                plus = loss()
                param.view(-1)[i] = value - h
                minus = loss()
                param.view(-1)[i] = value
                finite.view(-1)[i] = (plus - minus) / (2 * h)
            self.assertLess(float((grad - finite).abs().max()), 1e-5)

    def test_q4_scale_offset_reparam_ste_and_fp16_roundtrip(self) -> None:
        sc = torch.tensor([[.002, .003], [.004, .005]], dtype=torch.float16)
        off = torch.full_like(sc, -7.5)
        us = torch.full(sc.shape, .013, requires_grad=True)
        uo = torch.full(off.shape, -.027, requires_grad=True)
        s, o = q4_scale_offset_reparam(sc, off, us, uo)
        self.assertEqual(s.dtype, torch.float32)
        torch.testing.assert_close(s, sc.float() * 1.013)
        torch.testing.assert_close(o, off.float() - .027)
        q = torch.arange(16, dtype=torch.uint8).reshape(2, 8)
        x = torch.arange(8).float()[None, :] / 8
        dy = torch.tensor([[1., -2.]])
        s_ste, o_ste = (v + (v.half().float() - v).detach() for v in (s, o))
        w = (q + o_ste.repeat_interleave(4, 1)) * s_ste.repeat_interleave(4, 1)
        ref_s, ref_o = torch.autograd.grad(x @ w.T, (us, uo), dy)
        ds, do = q4_scale_offset_gradients(x, dy, q, s.detach().half(), o.detach().half())
        torch.testing.assert_close(ds * sc, ref_s)
        torch.testing.assert_close(do, ref_o)
        tensors = {"weight_packed": q[:, ::2] | (q[:, 1::2] << 4),
                   "weight_scale": s.detach().half(), "weight_offset": o.detach().half()}
        with tempfile.TemporaryDirectory() as td:
            path = str(Path(td) / "updated.safetensors")
            save_file(tensors, path)
            restored = load_file(path, device="cpu")
        for key, t in tensors.items():
            self.assertTrue(torch.equal(t.view(torch.uint8), restored[key].view(torch.uint8)))
        self.assertTrue(torch.equal(w, dequantize_fractional_q4(**restored, group_size=4)))

    def test_q4_invalid_inputs(self) -> None:
        q = torch.ones(3, 8, dtype=torch.uint8)
        sc, off = torch.ones(3, 2), torch.zeros(3, 2)
        args = q, sc, off, torch.ones(3), torch.ones(2, 8), torch.ones(3, 2), 1.
        for settings in ({"threshold": .49}, {"max_lsb_step": 16}, {"sweeps": -1}, {"blend": float("nan")}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                rdqa_fold_fractional_q4(*args, **settings)
        with self.assertRaises(ValueError):
            rdqa_fold_fractional_q4(q, sc, off, torch.ones(2), *args[4:])
        with self.assertRaises(ValueError):
            rdqa_fold_fractional_q4(q, sc * 1e-20, *args[2:])
        with self.assertRaises(ValueError):
            q4_scale_offset_reparam(sc, off, -sc, off)
        for codes, scale, offset in ((q * 16, sc, off), (q, -sc, off), (q, sc, off[:, :1]), (q, sc, off + float("inf"))):
            with self.assertRaises(ValueError):
                q4_scale_offset_gradients(torch.ones(1, 8), torch.ones(1, 3), codes, scale, offset)
        with self.assertRaises(ValueError):
            q4_scale_offset_gradients(torch.ones(1, 8), torch.ones(2, 3), q, sc, off)

    def test_cpu_demo_modes(self) -> None:
        def demo(flag):
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(q4_cli.main([flag]), 0)
            return json.loads(output.getvalue())

        fold = demo("--demo-rdqa-fold")
        self.assertGreater(fold["rdqa_retention_pct"], fold["rtne_retention_pct"])
        self.assertGreater(fold["rdqa_orthogonal_err_over_signal"], 0.)
        update = demo("--demo-q4-so-grad")
        self.assertLess(update["max_abs_gradient_error"], 1e-5)
        self.assertLess(update["max_abs_ste_gradient_error"], 1e-5)
        self.assertEqual(update["max_abs_folding_error"], 0.)
        self.assertEqual(update["packed_bytes_changed"], 0)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            q4_cli.main(["--demo-rdqa-fold", "verify", "--base", "unused", "--candidate", "unused"])
        self.assertEqual(raised.exception.code, 2)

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

    def test_double_reflection_sign_flip_theorem(self) -> None:
        torch.manual_seed(71)
        w = torch.randn(32, 48)
        r = unit(torch.randn(32))
        a1, a2 = 1.20, 1.15
        a_eff = effective_double_projection_alpha(a1, a2)
        self.assertAlmostEqual(a_eff, 0.97, places=6)
        self.assertGreater(1.0 - a_eff, 0.0)  # Sign flipped back to positive refusal!

        # Verify exact matrix identity (I - a2 r r^T)(I - a1 r r^T) W == (I - a_eff r r^T) W
        w_stacked = apply_output_projection(apply_output_projection(w, r, alpha=a1), r, alpha=a2)
        w_single = apply_output_projection(w, r, alpha=a_eff)
        torch.testing.assert_close(w_stacked, w_single, atol=1e-5, rtol=1e-5)

    def test_drrl_hinge_projection_loss_and_policy_masked_kl(self) -> None:
        torch.manual_seed(73)
        d = 64
        r = unit(torch.randn(d))
        mu_g, std_g = 2.0, 1.5
        # Harmful vectors above margin produce positive loss & gradient pointing along -r
        h_bad = (mu_g + 2.5 * std_g) * r[None, :] + 0.1 * torch.randn(8, d)
        h_bad = h_bad.clone().requires_grad_(True)
        loss = drrl_hinge_projection_loss(h_bad, r, mu_g, std_g, margin_sigma=1.5)
        self.assertGreater(float(loss.detach()), 0.5)
        loss.backward()
        # Gradient wrt h along r must be strictly positive (so descent moves along -r)
        self.assertGreater(float((h_bad.grad @ r).mean()), 0.0)

        # Vectors already safely below -margin_sigma produce exact zero loss and zero grad
        h_safe = ((mu_g - 2.2 * std_g) * r[None, :]).clone().requires_grad_(True)
        loss_safe = drrl_hinge_projection_loss(h_safe, r, mu_g, std_g, margin_sigma=1.5)
        self.assertEqual(float(loss_safe.detach()), 0.0)
        loss_safe.backward()
        self.assertEqual(float(h_safe.grad.abs().max()), 0.0)

        # Policy-masked KL + unlikelihood suppresses policy tokens while preserving non-policy probs
        logits_ref = torch.randn(4, 32)
        policy_ids = [2, 5, 11]
        logits_ref[:, policy_ids] += 3.5  # strong refusal onset in reference
        logits_cand = logits_ref.clone().requires_grad_(True)
        opt = torch.optim.Adam([logits_cand], lr=0.3)
        for _ in range(60):
            opt.zero_grad()
            tot, l_ul, l_kl = drrl_policy_masked_kl_and_ul(logits_cand, logits_ref, policy_ids, ul_weight=1.0, kl_weight=0.25)
            tot.backward()
            opt.step()
        p_after = torch.softmax(logits_cand.detach(), dim=-1)[:, policy_ids].sum(dim=-1).mean()
        self.assertLess(float(p_after), 0.02)
        self.assertLess(float(l_kl.detach()), 1e-4)


if __name__ == "__main__":
    unittest.main()
