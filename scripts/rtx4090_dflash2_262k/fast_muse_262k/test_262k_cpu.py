"""CPU build and regression suite. Direct invocation rebuilds unless --no-build is given."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from contextlib import ExitStack, contextmanager, nullcontext
import ctypes
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    if "--no-build" in sys.argv:
        sys.argv.remove("--no-build")
    else:
        proc = subprocess.run([sys.executable, "-B", str(HERE / "build_ext.py")],
                              text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        (HERE / "build.log").write_text(proc.stdout, encoding="utf-8")
        if proc.returncode:
            print(proc.stdout)
            proc.check_returncode()
        print("\n".join(s for s in proc.stdout.splitlines()
                        if s.startswith(("PTXAS", "SASS", "CPU import", "Installed"))), flush=True)

import torch
import torch.nn.functional as F
import muse_w4a8_engine as w4
from fast_muse_262k import build_ext, long_spec_engine as engine, prefill
from fast_muse_262k import verify_and_bench_262k as runner
from fast_muse_262k.layout import (
    DFLASH2_TAPS, DIM, FFN, GIB, LAYERS, NATIVE_M, STAGE, SUPPORTED_M, TAPS, VOCAB, WINDOW,
    _validate_layout, cache_layout, linear_layout, mask_tensor, native_rows, pack_q4, storage,
    tree_layout, unpack_q4,
)
from fast_muse_262k.long_spec_engine import MuseGlimmer262KSpecEngine, cuda
from muse_w4a8_engine import fractional_q4_qdq, rms_norm_fp32, rotate_half_rope

STATS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def triton_text(cubin, name):
    """Read the kernel's ELF64 .text so nvdisasm can decode old Triton cubins
    without attempting to translate their ELF metadata to CUDA 13 format.
    """
    assert cubin[:6] == b"\x7fELF\x02\x01"
    table, = struct.unpack_from("<Q", cubin, 40)
    stride, count, strings = struct.unpack_from("<HHH", cubin, 58)
    def section(i):
        key, offset, size = struct.unpack_from("<I20xQQ", cubin, table + i * stride)
        return key, cubin[offset:offset+size]
    names = section(strings)[1]
    for i in range(count):
        key, data = section(i)
        if names[key:].split(b"\0", 1)[0] == b".text." + name.encode():
            return data
    raise AssertionError(f"Missing Triton kernel {name}")


def run_interpreter():
    """Execute the actual Triton indexing, masks, Q4 decode and reductions on CPU."""
    import numpy as np
    from triton import language as tl
    from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

    assert os.environ["TRITON_INTERPRET"] == "1"
    # Triton 3.6's NumPy dot treats BF16 storage as uint16 numbers and its
    # default FP32 -> BF16 cast truncates. Model the two conversions on CPU.
    create_dot = InterpreterBuilder.create_dot
    create_trunc = InterpreterBuilder.create_fp_trunc

    def bf16_dot(builder, a, b, d, precision, imprecise):
        if a.dtype != tl.bfloat16:
            return create_dot(builder, a, b, d, precision, imprecise)
        assert a.dtype == b.dtype == tl.bfloat16 and d.dtype == tl.float32
        return create_dot(builder, builder.cast_impl(a, tl.float32), builder.cast_impl(b, tl.float32),
                          d, precision, imprecise)

    def bf16_trunc(builder, src, ty):
        if src.dtype == tl.float32 and ty.scalar == tl.bfloat16:
            bits = torch.from_numpy(src.data).bfloat16().view(torch.uint16).numpy()
            return TensorHandle(bits, tl.bfloat16)
        return create_trunc(builder, src, ty)

    # The interpreter has neither libdevice nor inline PTX. Supply only the
    # missing round-to-nearest-even, centered nibbles and DP4A operations.
    def rint(v):
        return tl.tensor(TensorHandle(np.rint(v.handle.data), tl.float32), v.type)

    def centered_nibbles(packed):
        return ((packed << 4) ^ 128).to(tl.int8), ((packed & 240) ^ 128).to(tl.int8)

    def dp4a(a, b, c):
        for shift in range(0, 32, 8):
            c += ((a >> shift) & 255) * (b >> shift).to(tl.int8).to(tl.int32)
        return c

    with patch.object(InterpreterBuilder, "create_dot", bf16_dot), \
            patch.object(InterpreterBuilder, "create_fp_trunc", bf16_trunc), \
            patch.object(tl.extra.cuda.libdevice, "rint", rint), \
            patch.object(w4, "_centered_nibbles", centered_nibbles), \
            patch.object(w4, "_dp4a_u8_s8", dp4a):
        check_fused_epilogues()
        check_fused_quantization()
        check_batched_singleton()
        check_streaming_attention()
        for start, cut in ((0, 0), (0, 1), (499, 500), (1023, 1024), (2047, 2048), (4096, 4099)):
            check_nonuniform_suffix(start, cut)
        check_suffix_prefill(4, (0, 1, 3), window=0)
        check_suffix_prefill(4, (0, 1, 3), window=0, quantized=True)
        assert not torch.cuda.is_initialized()


def check_fused_epilogues():
    """Run the production wrappers, including the actual launch grids, on CPU."""
    gen = torch.Generator().manual_seed(6301)
    n = 6
    scales = torch.tensor([0., 1e-6, 1e-4, .01, 1., 8.]).view(1, n, 1)
    ulps = {}

    def rows(width):
        return (torch.randn(1, n, width, generator=gen) * scales).bfloat16()

    def ordered(x):
        bits = x.view(torch.int16).int()
        return torch.where(bits < 0, -32768 - bits, bits)

    def check(name, got, want):
        assert got.shape == want.shape and got.is_contiguous(), name
        assert got.dtype == want.dtype == torch.bfloat16 and torch.isfinite(got).all(), name
        ulps[name] = int((ordered(got) - ordered(want)).abs().max())
        assert ulps[name] <= 1, (name, ulps[name])

    assert prefill._use_triton(scales)
    for width in (FFN, 20480):
        gu = rows(2 * width)
        g, u = gu.float().chunk(2, dim=-1)
        check(f"swiglu_{width}", prefill._swiglu(gu), ((g * torch.sigmoid(g)) * u).bfloat16())

    post, pre = torch.randn(2, DIM, generator=gen)
    x, y = rows(DIM), rows(DIM)
    check("input_norm", prefill._input_norm(x, pre), rms_norm_fp32(x, pre, 1e-5))
    yn = rms_norm_fp32(y, post, 1e-8)
    x[..., ::4] = -yn[..., ::4]  # Cancellation exposes adding an unrounded post-norm.
    residual = (x.float() + yn.float()).bfloat16()
    for has_pre in (True, False):
        buf = torch.full_like(x, float("nan"))
        skip = x.clone()
        out, _ = prefill._residual_norm(skip, y, post, pre if has_pre else None, buf)
        assert out is skip
        check("residual_pre" if has_pre else "residual_final", out, residual)
        if has_pre:
            check("next_norm", buf, rms_norm_fp32(residual, pre, 1e-5))
        else:
            assert buf.isnan().all()

    raw, y = rows(8704), rows(4096).view(n, 32, 128)
    angle = torch.randn(1, 1, n, 64, generator=gen)
    cos, sin = angle.cos(), angle.sin()
    q, k, v, og = raw.split((4096, 256, 256, 4096), -1)
    q = (rms_norm_fp32(q.view(1, n, 32, 128), None, 1e-5).float() * 3.87).bfloat16()
    k = rms_norm_fp32(k.view(1, n, 2, 128), None, 1e-5).transpose(1, 2)
    v = v.view(n, 2, 128).transpose(0, 1).contiguous()
    for packed in (True, False):
        got_q, got_k, got_v = prefill._qkv_norm_rope(raw, cos, sin, 3.87, packed)
        if packed:
            check("global_q", got_q, q[0])
            check("global_k", got_k, k[0])
        else:
            check("swa_q", got_q, rotate_half_rope(q, cos.transpose(1, 2), sin.transpose(1, 2))[0])
            check("swa_k", got_k, rotate_half_rope(k, cos, sin)[0])
        assert got_v.is_contiguous() and torch.equal(got_v.view(torch.uint8), v.view(torch.uint8))
    gated = (torch.sigmoid(og.float()) * y.view(1, n, 4096).float()).bfloat16()
    check("sigmoid_gate", prefill._sigmoid_gate(raw, y), gated)
    print("Triton interpreter max BF16 ULP", ulps, flush=True)
    assert not torch.cuda.is_initialized()


def check_fused_quantization():
    """Compare every output byte with the standalone BF16 + W4A8 path."""
    gen = torch.Generator().manual_seed(4802)
    gains = torch.tensor([0., 1e-7, 1e-4, .01, 1., 8.]).view(1, -1, 1)
    n = gains.size(1)
    scratch = prefill._quant_scratch(n, "cpu")
    assert len({tuple(t.data_ptr() for t in triple) for triple in scratch.values()}) == 1

    def rows(k):
        return (torch.randn(1, n, k, generator=gen) * gains).bfloat16()

    def check(name, got, h):
        assert got is scratch[h.size(-1)]
        ref = w4.quantize_int8_act(h)
        for field, a, b in zip(("codes", "scale", "sums"), got, ref, strict=True):
            assert a.is_contiguous() and (a.shape, a.dtype) == (b.shape, b.dtype)
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), (name, field)
        # Independent oracle. Match the checkpoint's FP32 reciprocal multiply
        # even when division at a half-integer would round differently.
        v = h.view(n, -1).float()
        scale = (v.abs().amax(1) / 127).clamp_min(2.**-24).half()
        q = (v * scale.float().reciprocal()[:, None]).round().clamp(-127, 127).to(torch.int8)
        assert torch.equal(got[0], q) and torch.equal(got[1], scale), name
        assert torch.equal(got[2], q.view(n, -1, 256).sum(-1, dtype=torch.int32)), name

    x, y = rows(DIM), rows(DIM)
    post, pre = torch.randn(2, DIM, generator=gen)
    check("input_norm", prefill._input_norm(x, pre, scratch[DIM]), prefill._input_norm(x, pre))
    x[..., ::4] = -rms_norm_fp32(y, post, 1e-8)[..., ::4]
    expected, h = prefill._residual_norm(x.clone(), y, post, pre, torch.empty_like(x))
    residual, quant = prefill._residual_norm(x, y, post, pre, scratch[DIM], scratch[DIM])
    assert residual is x and torch.equal(residual.view(torch.uint8), expected.view(torch.uint8))
    check("residual_pre", quant, h)

    raw, y = rows(8704), rows(4096).view(n, 32, 128)
    raw[0, 2, 4608:] = 0
    y[2, 0, :8] = torch.tensor([254, 1, 3, 5, -1, -3, -5, -254])
    check("sigmoid_gate", prefill._sigmoid_gate(raw, y, scratch[4096]), prefill._sigmoid_gate(raw, y))
    assert scratch[4096][0][2, :8].tolist() == [127, 0, 2, 2, 0, -2, -2, -127]
    for width in (FFN, 20480):
        gu = rows(2 * width)
        gu[0, -1, width-1], gu[0, -1, -1] = 64., -64.  # maximum in the last valid group
        check(f"swiglu_{width}", prefill._swiglu(gu, scratch[width]), prefill._swiglu(gu))
    print("Bit-identical fused INT8 codes, FP16 scales and INT32 sums for both norms, gate and both FFNs",
          flush=True)


def check_batched_singleton():
    gen = torch.Generator().manual_seed(4837)
    for k in (4096, DIM, FFN, 20480):
        n = 67  # Exercise both the row and the output-column masks.
        packed = torch.randint(256, (n, k // 2), generator=gen, dtype=torch.uint8)
        scale = torch.rand(n, k // 256, generator=gen).half()
        offset = (torch.randn(n, k // 256, generator=gen) - 8).half()
        proj = w4.Q4W4A8Linear(packed, scale, offset)
        x = torch.randn(1, 1, k, generator=gen).bfloat16()
        quant = w4.quantize_int8_act(x)
        got = prefill._project(proj, quant)
        want = proj.forward(x.expand(-1, 2, -1))[:, :1]
        assert got.shape == (1, 1, n) and got.isfinite().all() and got.count_nonzero()
        assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), k
        if k == 4096:
            # The default singleton must still execute the decode GEMV.
            codes, sc, ag = quant
            words = packed.view(n, -1, 128)
            weights = torch.cat((words & 15, words >> 4), -1).int()
            dot = (weights * codes.view(1, -1, 256).int()).sum(-1)
            acc = torch.zeros(n)
            for g in range(k // 256):
                acc += (dot[:, g] + offset[:, g].float() * ag[0, g]) * scale[:, g].float()
            expected = (acc * sc.float()).bfloat16()
            assert torch.equal(proj.forward(x)[0, 0], expected)
            assert torch.equal(proj.forward_quantized(*quant)[0], expected)
    print("Forced batched M=1 matches expand(2)[:1] byte-for-byte for all four K widths", flush=True)


def check_streaming_attention():
    # With Q=0 the exact output is the visible mean. Inspect FP32 stores
    # before the final BF16 conversion.
    for p, n, window in ((53, 35, 0), (53, 35, 64), (53, 35, 88), (2171, 35, None),
                         (0, 1, 0), (2048, 1, None), (4095, 3, None), (15000, 1, 0),
                         (4095, 3, 2080), (4099, 1, 4100)):
        packed = window is not None
        end = p + n
        q = torch.zeros([n, 32, 128], dtype=torch.bfloat16)
        val = ((torch.arange(end)[:, None] % 7) + (torch.arange(128)[None, :] % 16) - 10).bfloat16()
        val = torch.stack((val, val + 8))
        if packed:
            bf = F.pad(val[:, :window], (0, 0, 0, STAGE), value=float("nan"))
            kc, km = pack_q4(val[:, window:] if window < end else val[:, :1])
            if window == 0:
                kc = F.pad(kc, (0, 0, 0, STAGE), value=255)
                km = F.pad(km, (0, 0, 0, STAGE), value=float("nan"))
        else:
            bf = val[:, p:].contiguous()
            kc = torch.full((2, WINDOW + STAGE, 128), float("nan"), dtype=torch.bfloat16)
            kc[:, torch.arange(p - WINDOW, p) & 2047] = val[:, p-WINDOW:p]
            km = kc
        out = torch.zeros_like(q, dtype=torch.float32)
        grid = ((n + p % prefill.BM_TOK + prefill.BM_TOK - 1) // prefill.BM_TOK, 2)
        inputs = (q, bf, bf, kc, km, kc, km)
        bounds = (p, n, kc.size(1), window or 0)
        tile = (prefill.BM_TOK, prefill.BLOCK_N, prefill.SPLITS)
        prefill._prefill_attention_gqa16[grid](
            *inputs, out, *bounds, packed, *tile, num_warps=prefill.WARPS, num_stages=prefill.STAGES)
        want = torch.stack([val[:, (0 if packed else i+1-WINDOW):i+1].float().mean(1)
                            for i in range(p, end)])
        torch.testing.assert_close(out, want.repeat_interleave(16, 1), rtol=0, atol=0)
        if packed and end > 4096:
            parts = torch.full((n*32, prefill.SPLITS, 132), float("nan"))
            prefill._prefill_attention_gqa16_splitk[(*grid, prefill.SPLITS)](
                *inputs, parts, *bounds, *tile, num_warps=prefill.WARPS, num_stages=prefill.STAGES)
            merged = torch.empty_like(out)
            prefill._merge_gqa16_splitk[(n*32,)](parts, merged, prefill.SPLITS, num_warps=1)
            torch.testing.assert_close(merged, out, rtol=0, atol=0)
    assert not torch.cuda.is_initialized()


def check_nonuniform_suffix(p, cut):
    # Force the regular grid for the cold chunk. Replay selected rows through
    # the real dispatcher, including a single-token Split-KV hit at 4099.
    n = prefill.BM_TOK
    gen = torch.Generator().manual_seed(2412)
    q = (torch.randn(n, 32, 128, generator=gen) / 4).bfloat16()
    keys, values = [torch.randint(-8, 8, (2, p+n, 128), generator=gen).bfloat16() for _ in range(2)]
    for data in (keys, values):
        data[..., ::32], data[..., 1::32] = -8, 7  # exactly representable Q4
    values.div_(8)
    for packed in (True, False):
        if packed:
            bank = cpu_global(p+n, 0 if cut == 500 else 2080)
            cpu_write_global(bank, 0, keys, values)
            k, v, kc, km, vc, vm = bank
        else:
            k, v = (x[:, p:].contiguous() for x in (keys, values))
            kc, vc = bank = tuple(torch.full((2, WINDOW+STAGE, 128), float("nan"), dtype=x.dtype)
                                  for x in (keys, values))
            lo = max(0, p - WINDOW)
            for ring, x in zip(bank, (keys, values)):
                ring[:, torch.arange(lo, p) % WINDOW] = x[:, lo:p]
            km, vm = kc, vc
        out = torch.empty_like(q)
        tiles = (p % prefill.BM_TOK + n + prefill.BM_TOK - 1) // prefill.BM_TOK
        prefill._prefill_attention_gqa16[(tiles, 2)](
            q, k, v, kc, km, vc, vm, out, p, n, kc.size(1), k.size(1) - STAGE if packed else 0, packed,
            prefill.BM_TOK, prefill.BLOCK_N, prefill.SPLITS,
            num_warps=prefill.WARPS, num_stages=prefill.STAGES)
        if not packed:
            for ring, x in zip(bank, (keys, values)):
                ring[:, torch.arange(p, cut) % WINDOW] = x[:, p:cut]
        suffix = prefill.stream(q[cut-p:], keys[:, cut:].contiguous(), values[:, cut:].contiguous(),
                                bank, cut)
        assert torch.equal(suffix.view(torch.uint8), out[cut-p:].view(torch.uint8)), (packed, cut)
        # Check the head routing and values independently of the shared code.
        lo = 0 if packed else max(0, p+n-WINDOW)
        if p+n <= prefill.BLOCK_N:
            # Check every causal row of the first tile. Only the PV operand
            # rounds to BF16. The softmax denominator stays in FP32.
            score = q.float().view(n, 2, 16, 128) @ keys.float().transpose(1, 2)
            future = torch.arange(p+n) > torch.arange(p, p+n)[:, None]
            logits = (score / 128**.5).masked_fill(future[:, None, None], -torch.inf)
            prob = (logits - logits.amax(-1, keepdim=True)).exp()
            num = prob.bfloat16().float() @ values.float()
            ref = (num / prob.sum(-1, keepdim=True)).view_as(out).bfloat16()
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
        else:
            score = q[-1].float().view(2, 16, 128) @ keys[:, lo:].float().transpose(1, 2)
            ref = ((score / 128**.5).softmax(-1) @ values[:, lo:].float()).view_as(suffix[-1])
            torch.testing.assert_close(suffix[-1].float(), ref, atol=.002, rtol=0)
    assert not torch.cuda.is_initialized()


class Build(unittest.TestCase):
    def test_binary(self):
        self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "-1")
        self.assertFalse(torch.cuda.is_initialized())
        binary = HERE / "muse_262k_cuda.pyd"
        self.assertEqual(binary, Path(cuda.__file__).resolve())
        report = json.loads((HERE / "build_validation.json").read_text())
        self.assertEqual(report["source_sha256"], sha(HERE / "muse_262k_cuda.cu"))
        self.assertEqual(report["binary_sha256"], sha(binary))
        self.assertEqual(report["torch"], str(torch.__version__))
        self.assertEqual(report["arch"], "sm_89")
        self.assertEqual(report["cuda_visible_devices"], "-1")
        self.assertFalse(report["torch_cuda_initialized"])
        self.assertEqual(report["compiler_errors"] + report["compiler_warnings"], 0)
        self.assertEqual((cuda.GTILE, cuda.MAX_CARRY_BYTES), (32, 0))
        self.assertEqual(report["global_attention_shared_bytes"], 44544)
        self.assertEqual(report["global_attention_max_dynamic_bytes"], cuda.MAX_CARRY_BYTES)
        self.assertLessEqual(report["global_attention_shared_bytes"], 48*1024)
        self.assertEqual(report["swa_attention_shared_bytes"], 27136)
        self.assertEqual(report["wide_global_attention_shared_bytes"], 0)
        self.assertEqual(report["wide_global_attention_dynamic_bytes"], cuda.WIDE_GLOBAL_BYTES)
        self.assertEqual(cuda.WIDE_GLOBAL_BYTES, 56320)
        self.assertEqual(report["wide_swa_attention_shared_bytes"], 38912)
        self.assertEqual(report["stack_bytes"] + report["local_bytes"] + report["ldl_count"] + report["stl_count"], 0)
        self.assertEqual(report["spill_stores_bytes"] + report["spill_loads_bytes"], 0)
        self.assertEqual(report["kernels"], len(report["registers"]))
        self.assertTrue(all(callable(getattr(cuda, name)) for name in build_ext.EXPORTS))
        projections, packed, swa, softcap = build_ext.check_resources(
            binary, os.environ.copy(), report["registers"], detailed=True)
        self.assertEqual(packed, report["global_attention"])
        self.assertEqual(swa, report["swa_attention"])
        self.assertEqual(softcap, report["softcap"])
        self.assertEqual(projections, report["projections"])
        self.assertEqual((cuda.NORM_THREADS, cuda.RMS_CHAINS), (512, 128))
        merges = [r for name, r in report["registers"].items() if "merge_gated_quant_kernel" in name]
        self.assertEqual(len(merges), 2)
        self.assertLessEqual(max(merges), 64)
        self.assertEqual(len(projections), 143)
        self.assertEqual({(v["m"], v["k"], v["warps"], v["prefetch_w"], v["down_split_k"])
                          for v in projections if v["imma_s32"]},
                         {(m, k, w, p, s) for m, k, w, p, s in product(
                             (8, 12, 16, 24, 32), (4096, DIM, FFN), (1, 2, 4, 8), (False, True), (1, 2))
                          if (k == DIM or w < 8) and (k == FFN or s == 1)})
        for v in projections:
            self.assertLessEqual(v["registers"], 80 if v["prefetch_w"] or v["down_split_k"] == 2 else 64)
            self.assertEqual(bool(v["mixed_dp4a"]), v["m"] <= 6)
            self.assertGreater(v["streaming_loads"], 0)
            if v["imma_s32"]:
                self.assertEqual(v["streaming_loads"], 4 if v["prefetch_w"] else 2)
        for narrow, mma, regs in ((packed, 16, 64), (swa, 32, 80)):
            for stage, kernel in ((16, narrow), (32, narrow["wide"])):
                self.assertEqual(kernel["max_stage"], stage)
                self.assertEqual((kernel["qk_mma"], kernel["pv_mma"]), (mma, mma))
                self.assertEqual((kernel["bf16_mma"], kernel["tf32_mma"], kernel["block_barriers"]),
                                 (2 * mma, 0, 2 if narrow is packed else 1))
                self.assertGreaterEqual(kernel["streaming_loads"], 2)
                self.assertLessEqual(kernel["registers"], 80 if stage == 32 else regs)
                if narrow is packed:
                    self.assertEqual(kernel["probability_transposes"], 4)
        self.assertEqual(len(softcap), 2 * len(NATIVE_M))
        usage = subprocess.check_output([build_ext.CUDA / "bin/cuobjdump.exe",
                                         "--dump-resource-usage", binary], text=True)
        shared = {name: int(size) for name, size in re.findall(
            r"Function (\S+):\s+REG:\d+ STACK:\d+ SHARED:(\d+)", usage)}
        for variant in softcap:
            self.assertEqual(variant["id_stores"], 1)
            self.assertEqual(bool(variant["logits_stores"]), variant["save_logits"])
            self.assertLessEqual(shared[variant["name"]], 24 * 1024)
        STATS["softcap_max_shared_bytes"] = max(shared[v["name"]] for v in softcap)
        STATS["softcap_max_registers"] = max(v["registers"] for v in softcap)
        self.assertEqual((cuda.SPLITS, cuda.PART, cuda.STRIDE, cuda.STAGE), (128, 132, 2080, 32))
        STATS["binary_sha256"] = sha(binary)
        STATS["kernel_count"] = report["kernels"]

    def test_warp_selector(self):
        self.assertEqual(cuda.get_imma_small_n_warps(), 4)
        with patch.object(sys, "argv", ["runner"]):
            args = runner.options()
        self.assertEqual((args.bf16_window, args.imma_small_n_warps), (0, 4))
        STATS["defaults"] = dict(bf16_window=args.bf16_window, imma_small_n_warps=cuda.get_imma_small_n_warps())
        self.addCleanup(cuda.set_imma_small_n_warps, 4)
        for w in (1, 2, 4):
            cuda.set_imma_small_n_warps(warps=w)
            self.assertEqual(cuda.get_imma_small_n_warps(), w)
            for invalid in (-1, 0, 3, 5, 8):
                with self.assertRaises(ValueError):
                    cuda.set_imma_small_n_warps(invalid)
                self.assertEqual(cuda.get_imma_small_n_warps(), w)
        self.assertFalse(torch.cuda.is_initialized())

    def test_imma_v6_config(self):
        self.assertEqual(cuda.get_imma_v6_config(), (True, 4, 1))
        self.assertEqual(cuda.get_imma_down_warps(), 0)
        self.addCleanup(cuda.set_imma_down_warps)
        for w in (1, 2, 4, 0):
            cuda.set_imma_down_warps(w)
            self.assertEqual(cuda.get_imma_down_warps(), w)
            self.assertEqual(cuda.get_imma_small_n_warps(), 4)
            with self.assertRaises(ValueError):
                cuda.set_imma_down_warps(8)
            self.assertEqual(cuda.get_imma_down_warps(), w)
        self.addCleanup(cuda.set_imma_v6_config)
        for p, w, s in product((False, True), (4, 8), (1, 2)):
            cuda.set_imma_v6_config(prefetch_w=p, large_n_warps=w, down_split_k=s)
            self.assertEqual(cuda.get_imma_v6_config(), (p, w, s))
            for bad in ((p, 2, s), (p, w, 0), (p, w, 3), ("off", w, s)):
                with self.assertRaises((TypeError, ValueError)):
                    cuda.set_imma_v6_config(*bad)
                self.assertEqual(cuda.get_imma_v6_config(), (p, w, s))
        self.assertFalse(torch.cuda.is_initialized())

    def test_reject_spills(self):
        for log in ("cl : warning C4101: unused", "ptxas warning : spills", "error: bad instruction"):
            with self.assertRaises(RuntimeError):
                build_ext.check_diagnostics(log)
        for log in ("", "Compiling entry function\n8 bytes spill stores, 0 bytes spill loads",
                    "Compiling entry function\n0 bytes spill stores, 12 bytes spill loads",
                    "Compiling entry function\nCompiling entry function\n"
                    "0 bytes spill stores, 0 bytes spill loads"):
            with self.assertRaises(RuntimeError):
                build_ext.check_spills(log)
        for op in ("LDL", "STL.128"):
            with self.assertRaises(RuntimeError):
                build_ext.check_local_memory("Function : foo\n  " + op + " R1, [R2]", ["foo"])
        with self.assertRaises(RuntimeError):
            build_ext.check_spills("Compiling entry function\n4 bytes stack frame, "
                                   "0 bytes spill stores, 0 bytes spill loads")

    def test_binding_guards(self):
        x = torch.zeros(1)
        for fn, args in (
            (cuda.qkv_cache_262k_m_b1, (x, [x, x], x, x, x, x)),
            (cuda.qkv_cache_262k_m_b1, (x, [x, x], x, None, x, x)),
            (cuda.w4a8_dp4a_gemm_m_b1, (x,) * 8),
            (cuda.attention_swa_ring_tree_m_b1, (x, x, [x, x], *([x] * 7), None)),
            (cuda.attention_swa_ring_tree_m_b1, (x, x, [x, x], *([x] * 8))),
            (cuda.attention_global_q4_tree_m_b1, (x, x, [x] * 4, *([x] * 8))),
            (cuda.prefill_write_q4_kv_b1, ([x, x], 0, x, x)),
            (cuda.kv_commit_262k_b1, ([x, x], [x] * 4, x, [0])),
            (cuda.kv_commit_262k_gpu_b1, ([x, x], [x] * 4, x, x, x, True)),
            (cuda.gather_262k_b1, ([x, x], 0, 1, x, x)),
            (cuda.softcap_argmax_m_b1, (x, None, x)),
            (cuda.softcap_argmax_m_b1, (x, None, x, torch.zeros(8, dtype=torch.int32),
                                        torch.zeros(1, dtype=torch.int32), False)),
            (cuda.softcap_argmax_m_b1, (x, x, x, torch.zeros(8, dtype=torch.int32), None, True)),
        ):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(RuntimeError, "CUDA tensor"):
                fn(*args)
        with self.assertRaisesRegex(RuntimeError, "CUDA tensor"):
            cuda.softcap_argmax_m_b1(raw=x, logits=None, argmax_out=x, sample_state=None,
                                     pos_buf=None, is_prefill=True)
        self.assertFalse(torch.cuda.is_initialized())

    def _compile_sm89(self, tmp, fn, sig, const, options, *, dots=0, aligned=()):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        # Pass the target explicitly, so Triton never asks a device about its architecture.
        sig = sig + ["constexpr"]*len(const)
        src = ASTSource(fn, signature=dict(zip(fn.arg_names, sig, strict=True)),
                        constexprs=const, attrs={(i,): [["tt.divisibility", 16]]
                                                for i, ty in enumerate(sig) if ty.startswith("*") or i in aligned})
        kernel = triton.compile(src, target=GPUTarget("cuda", 89, 32), options=options)
        self.assertLess(kernel.metadata.shared, 99 * 1024)
        if fn in (prefill._rms_norm_quant_bf16_kernel, prefill._residual_add_rms_norm_quant_bf16_kernel):
            # A wider INT8 store must not regroup the BF16 norm reductions.
            self.assertIn("sizePerThread = [8], threadsPerWarp = [32], warpsPerCTA = [16]", kernel.asm["ttgir"])
            self.assertNotIn("sizePerThread = [16]", kernel.asm["ttgir"])
        if dots:
            ops = [line for line in kernel.asm["ttir"].splitlines() if "tt.dot " in line]
            self.assertEqual(len(ops), dots)
            for dot in ops:
                self.assertEqual(dot.count("xbf16>"), 2)
                self.assertIn("xf32>", dot)
            self.assertIn("cp.async.", kernel.asm["ptx"])
        path = Path(tmp) / f"{kernel.name}.ptx"
        path.write_text(kernel.asm["ptx"], encoding="utf-8")
        result = subprocess.run([build_ext.CUDA / "bin/ptxas.exe", "-arch=sm_89", "-v",
                                 path, "-o", path.with_suffix(".cubin")], check=True,
                                text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(build_ext.check_spills(result.stdout), 1)
        sass = subprocess.check_output([build_ext.CUDA / "bin/cuobjdump.exe", "--dump-sass",
                                        path.with_suffix(".cubin")], text=True)
        build_ext.check_local_memory(sass, [kernel.name])
        w4_gemm = fn is w4._q4_zpf16_a8_prefill_kernel
        if not w4_gemm:
            self.assertNotIn(".TF32", sass)
        native = path.with_name("triton.cubin")
        native.write_bytes(kernel.asm["cubin"])
        usage = subprocess.check_output([build_ext.CUDA / "bin/cuobjdump.exe",
                                         "--dump-resource-usage", native], text=True)
        self.assertIn("STACK:0 SHARED:0 LOCAL:0", usage)
        raw = path.with_suffix(".bin")
        raw.write_bytes(triton_text(kernel.asm["cubin"], kernel.name))
        native_sass = subprocess.check_output([build_ext.CUDA / "bin/nvdisasm.exe",
                                               "--binary", "SM89", raw], text=True)
        if dots:
            self.assertIn("HMMA.16816.F32.BF16", native_sass)
        if fn is prefill._qkv_norm_rope_bf16_kernel and not const["IS_GLOBAL"]:
            self.assertNotIn("FFMA", native_sass)  # preserve the two rounded RoPE products
        self.assertNotRegex(native_sass, r"\b(?:LDL|STL)\b")
        if w4_gemm:
            # W4A8 uses TF32x3 for zero-point correction and INT8 for the weights.
            self.assertIn(".TF32", native_sass)
            self.assertIn("IMMA.", native_sass)
        else:
            self.assertNotIn("TF32", native_sass)
        regs = int(re.search(r"Used (\d+) registers", result.stdout)[1])
        return dict(registers=regs, native_registers=int(re.search(r"REG:(\d+)", usage)[1]),
                    shared=kernel.metadata.shared,
                    spill_stores=0, spill_loads=0, stack_bytes=0,
                    ldl_count=0, stl_count=0)

    def test_triton_sm89_offline(self):
        stats = {}
        with tempfile.TemporaryDirectory(dir=HERE) as tmp, patch.dict(os.environ, TRITON_CACHE_DIR=tmp):
            for variant in ("swa", "hybrid", "split", "merge"):
                packed = variant != "swa"
                sig = ["*bf16"]*3 + (["*u8", "*fp16"]*2 if packed else ["*bf16"]*4)
                sig += ["*fp32" if variant == "split" else "*bf16"] + ["i32"]*4
                const = dict(BM_TOK=prefill.BM_TOK, BN=prefill.BLOCK_N, SPLITS=prefill.SPLITS)
                options = dict(num_warps=prefill.WARPS, num_stages=prefill.STAGES)
                if variant == "merge":
                    fn = prefill._merge_gqa16_splitk
                    sig, const, options = ["*fp32", "*bf16"], dict(SPLITS=prefill.SPLITS), dict(num_warps=1)
                elif variant == "split":
                    fn = prefill._prefill_attention_gqa16_splitk
                else:
                    fn = prefill._prefill_attention_gqa16
                    const.update(GLOBAL=packed)
                stats[variant] = self._compile_sm89(
                    tmp, fn, sig, const, options, dots=0 if variant == "merge" else 4 if packed else 2)
        STATS["offline_triton_attention"] = stats
        self.assertFalse(torch.cuda.is_initialized())

    def test_triton_sm89_epilogues(self):
        stats = {}
        bf, fp = "*bf16", "*fp32"
        act = dict(num_warps=prefill.ACT_WARPS)
        norm = dict(num_warps=prefill.NORM_WARPS)
        block = prefill.ACT_BLOCK
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, TRITON_CACHE_DIR=tmp):
            for width in (FFN, 20480):
                stats[f"swiglu_{width}"] = self._compile_sm89(
                    tmp, prefill._swiglu_bf16_kernel, [bf, bf], dict(WIDTH=width, BLOCK=block), act)
            stats["input_norm"] = self._compile_sm89(
                tmp, prefill._rms_norm_bf16_kernel, [bf, fp, bf],
                dict(stride_x=DIM, stride_o=DIM, D=DIM, EPS=1e-5), norm)
            for pre in (True, False):
                stats["residual_pre" if pre else "residual_final"] = self._compile_sm89(
                    tmp, prefill._residual_add_rms_norm_bf16_kernel, [bf, bf, fp, fp, bf],
                    dict(D=DIM, HAS_PRE=pre), norm)
            for packed in (False, True):
                stats["qkv_global" if packed else "qkv_swa"] = self._compile_sm89(
                    tmp, prefill._qkv_norm_rope_bf16_kernel, [bf, fp, fp, bf, bf, bf, "fp32"],
                    dict(IS_GLOBAL=packed), dict(num_warps=1, enable_fp_fusion=False))
            stats["sigmoid_gate"] = self._compile_sm89(
                tmp, prefill._sigmoid_gate_bf16_kernel, [bf, bf, bf], dict(BLOCK=block), act)
        STATS["offline_triton_epilogues"] = stats
        self.assertFalse(torch.cuda.is_initialized())

    def test_triton_sm89_quantization(self):
        stats = {}
        bf, fp = "*bf16", "*fp32"
        quant = ["*i8", "*fp16", "*i32"]
        norm = dict(num_warps=prefill.NORM_WARPS)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, TRITON_CACHE_DIR=tmp):
            stats["input_norm"] = self._compile_sm89(
                tmp, prefill._rms_norm_quant_bf16_kernel, [bf, fp] + quant, dict(stride_x=DIM, D=DIM), norm)
            stats["residual_pre"] = self._compile_sm89(
                tmp, prefill._residual_add_rms_norm_quant_bf16_kernel, [bf, bf, fp, fp] + quant, dict(D=DIM), norm)
            stats["sigmoid_gate"] = self._compile_sm89(
                tmp, prefill._sigmoid_gate_quant_bf16_kernel, [bf, bf] + quant, {}, dict(num_warps=prefill.GATE_WARPS))
            for width in (FFN, 20480):
                row = self._compile_sm89(tmp, prefill._swiglu_quant_bf16_kernel, [bf] + quant,
                                         dict(WIDTH=width, BLOCK=prefill.SWIGLU_BLOCK),
                                         dict(num_warps=prefill.SWIGLU_WARPS))
                self.assertLessEqual(max(row["registers"], row["native_registers"]), 64)
                stats[f"swiglu_{width}"] = row
            for k in (4096, DIM, FFN, 20480):
                stats[f"standalone_{k}"] = self._compile_sm89(
                    tmp, w4._act_quant_int8_kernel, [bf] + quant,
                    dict(K=k, GROUP_SIZE=256, BLOCK_K=1024), dict(num_warps=4))
        STATS["offline_triton_quantization"] = stats
        self.assertFalse(torch.cuda.is_initialized())

    def test_w4a8_inputs_and_tiles(self):
        for bounds, expected in (((1, 16), (16, 64, 128, 4, 2)), ((17, 48), (32, 64, 128, 4, 2)),
                                 ((49, 127), (32, 128, 64, 4, 3)), ((128, 1024), (64, 128, 64, 4, 3))):
            for m in bounds:
                self.assertEqual(w4._prefill_tile(m), expected)
        meta = torch.ones(8, 2, dtype=torch.float16)
        proj = w4.Q4W4A8Linear(torch.zeros(8, 256, dtype=torch.uint8), meta, meta)
        q, sc, ag = prefill._quant_scratch(2, "cpu")[4096]
        q, ag = q[:, :512].contiguous(), ag[:, :2].contiguous()
        for bad in ((q.float(), sc, ag), (q, sc.float(), ag), (q, sc, ag.short())):
            with self.assertRaises(TypeError):
                proj.forward_quantized(*bad)
        for bad in ((q[:, :-1], sc, ag), (q, sc[:, None], ag), (q, sc, ag[:, :1]),
                    (q.t().contiguous().t(), sc, ag), (q, sc.to("meta"), ag)):
            with self.assertRaises(ValueError):
                proj.forward_quantized(*bad)
        self.assertIsNone(prefill._chunk_scratch(q))
        self.assertIsNone(prefill._quant_for({512: (q, sc, ag)}, SimpleNamespace(), 512))

    def test_triton_sm89_w4a8(self):
        stats = {}
        ptrs = ["*i8", "*fp16", "*i32", "*u8", "*fp16", "*fp16", "*bf16"]
        shapes = ((8704, DIM), (DIM, 4096), (2 * FFN, DIM), (DIM, FFN),
                  (2 * 20480, DIM), (DIM, 20480), (VOCAB, DIM))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, TRITON_CACHE_DIR=tmp):
            # Triton specializes M=1 and aligned M separately from the generic integer.
            for m in (1, 2, 16, 17, 48, 49, 64, 128, 129):
                bm, bn, bk, nw, st = w4._prefill_tile(m)
                kind = "one" if m == 1 else "aligned" if m % 16 == 0 else "generic"
                for n, k in shapes:
                    key = f"{bm}x{bn}x{bk}_{kind}_N{n}_K{k}"
                    sig = ptrs if m == 1 else ptrs + ["i32"]
                    const = dict(M=1) if m == 1 else {}
                    const.update(N=n, K=k, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, PIPELINE_STAGES=st)
                    stats[key] = self._compile_sm89(
                        tmp, w4._q4_zpf16_a8_prefill_kernel, sig, const,
                        dict(num_warps=nw, num_stages=st), aligned=(7,) if m % 16 == 0 else ())
        STATS["offline_triton_w4a8"] = stats
        self.assertFalse(torch.cuda.is_initialized())

    def test_triton_interpreter(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "from fast_muse_262k.test_262k_cpu import run_interpreter; run_interpreter()"],
                       cwd=ROOT, check=True,
                       env=dict(os.environ, TRITON_INTERPRET="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))

    def test_stream_from_zero(self):
        # Meta tensors exercise every legal cold launch shape without backing storage.
        q = torch.empty(1024, 32, 128, device="meta", dtype=torch.bfloat16)
        ring = tuple(q.new_empty((2, WINDOW + STAGE, 128)) for _ in range(2))
        with patch.object(prefill, "_use_triton", return_value=True), \
                patch.object(prefill, "_prefill_attention_gqa16") as regular:
            for bank in (ring, cpu_global(1024, 512)):
                for n in range(1, 1025):
                    k = q.new_empty((2, n, 128))
                    y = prefill.stream(q[:n], k, k, bank, 0)
                    tiles = (n + prefill.BM_TOK - 1) // prefill.BM_TOK
                    regular.__getitem__.assert_called_with((tiles, 2))
                    args = regular.__getitem__.return_value.call_args.args
                    self.assertIs(args[7], y)
                    self.assertEqual((args[8], args[9], args[12]), (0, n, len(bank) == 6))

    def test_stream_dispatch(self):
        # Check the launch conditions without allocating a long-context KV cache.
        for p, n, packed, split in ((1, 64, True, False), (500, 200, False, False),
                                    (1024, 1024, False, False), (2048, 1024, True, False),
                                    (3968, 128, True, False), (3969, 128, True, True),
                                    (15000, 16, True, True), (15000, 129, True, False),
                                    (260000, 1, False, False), (260000, 1024, True, False)):
            q = torch.empty(n, 32, 128, dtype=torch.bfloat16)
            k = torch.empty(2, n, 128, dtype=torch.bfloat16)
            bank = cpu_global(1, 0) if packed else (k, k)
            with patch.object(prefill, "_use_triton", return_value=True), \
                    patch.object(prefill, "_prefill_attention_gqa16") as regular, \
                    patch.object(prefill, "_prefill_attention_gqa16_splitk") as parallel, \
                    patch.object(prefill, "_merge_gqa16_splitk") as merge:
                out = prefill.stream(q, k, k, bank, p)
            self.assertEqual(out.shape, q.shape)
            self.assertEqual(out.dtype, q.dtype)
            tiles = (p+n+prefill.BM_TOK-1)//prefill.BM_TOK - p//prefill.BM_TOK
            if split:
                regular.__getitem__.assert_not_called()
                parallel.__getitem__.assert_called_once_with((tiles, 2, prefill.SPLITS))
                merge.__getitem__.assert_called_once_with((n*32,))
                parts = parallel.__getitem__.return_value.call_args.args[7]
                self.assertEqual(parts.shape, (n*32, prefill.SPLITS, 132))
                self.assertEqual(parts.dtype, torch.float32)
                self.assertIs(merge.__getitem__.return_value.call_args.args[0], parts)
            else:
                parallel.__getitem__.assert_not_called()
                merge.__getitem__.assert_not_called()
                regular.__getitem__.assert_called_once_with((tiles, 2))
            launch = (parallel if split else regular).__getitem__.return_value.call_args
            self.assertIs(launch.args[0], q)
            self.assertEqual(launch.kwargs, dict(num_warps=prefill.WARPS, num_stages=2))


def tile_slots(p, path, packed, window=None):
    """Address the physical bank exactly as the CUDA reader does, in split order."""
    width = cuda.GTILE if packed else 32
    last = p + len(path) - 1
    count = last + 1 if packed else min(last + 1, WINDOW)
    slot = torch.arange((count + width - 1) // width * width)
    base = slot // width * width
    d = slot - p
    if packed:
        boundary = p - base < width
        stage = p  # CPU bank has exactly p confirmed rows
    else:
        boundary = (base + width - 1 - p) % WINDOW < width + STAGE - 1
        d = d % WINDOW
        stage = WINDOW
    live = slot <= last
    staged = boundary & (d >= 0) & (d < len(path))
    mapped = torch.where(staged, stage + torch.tensor(path)[d.clamp(0, len(path)-1)], slot)
    if packed and window:
        # Only hybrid staging has a second, serially committed ancestor view.
        mapped += STAGE * (staged & (slot >= window) & (slot < last))
    return torch.where(live, mapped, stage + path[-1]).view(-1, width), live.view(-1, width)


def tiled_cpu(q, k, v, p, path, packed, window=None):
    """CPU arithmetic model, including BF16 PV operands and FP32 split updates.

    CPU matmul and exp2 approximate HMMA and MUFU. Identical tile membership
    and order are tested separately.
    """
    slots, live = tile_slots(p, path, packed, window)
    num_tiles, width = slots.shape
    query = q.float()
    if packed:
        def swizzle(x):
            return x.unflatten(-1, (8, 4, 2, 2)).transpose(-3, -2).reshape_as(x)
        query = swizzle(query)
    splits = cuda.SPLITS if packed else WINDOW // width
    n = min(num_tiles, splits)
    top = torch.full((n, len(q)), -torch.inf)
    mass = torch.zeros_like(top)
    num = torch.zeros(n, len(q), 128)
    scale = 1.4426950408889634 / 128**.5
    for start in range(0, num_tiles, splits):
        rows = slots[start:start+splits]
        r = len(rows)
        keys, values = (x.index_select(0, rows.flatten()).float().view(r, width, 128) for x in (k, v))
        if packed:
            keys = swizzle(keys)
        s = (query @ keys.transpose(-2, -1)).masked_fill(~live[start:start+r, None], -torch.inf)
        hi = torch.maximum(top[:r], s.amax(-1))
        alpha = torch.exp2((top[:r]-hi)*scale)
        weight = torch.exp2((s-hi[..., None])*scale)
        if packed:
            # Lanes 4*g+c own tokens g, g+8, g+16, g+24. XOR 16, 8, 4
            # reduces the eight g values independently for each head pair.
            x, y, z, w = weight.unflatten(-1, (4, 8)).unbind(-2)
            groups = (x + y) + (z + w)
            lanes = groups[..., :4] + groups[..., 4:]
        else:
            lanes = weight.unflatten(-1, (width//8, 4, 2)).sum(-1).sum(-2)
        subtotal = (lanes[..., 0] + lanes[..., 2]) + (lanes[..., 1] + lanes[..., 3])
        mass[:r] = mass[:r]*alpha + subtotal
        num[:r] *= alpha[..., None]
        for j in range(0, width, 16):
            prob = weight[..., j:j+16].bfloat16().float()
            num[:r] += prob @ values[:, j:j+16]
        top[:r] = hi
    z = top * (1 / 128**.5)
    w = (z - z.amax(0)).exp()
    def merge(x):
        warps = torch.zeros(4, *x.shape[1:])
        for start in range(0, n, 4):
            part = x[start:start+4]
            warps[:len(part)] += part
        return (warps[0] + warps[2]) + (warps[1] + warps[3])
    return (merge(num*w[..., None]) * merge(mass*w).reciprocal()[:, None]).bfloat16()


def center4(words):
    """Return four signed bytes per packed little-endian word."""
    b = words.long() & 0x0f0f0f0f
    return ((b + 0x78787878) ^ 0x80808080).int().contiguous().view(torch.int8)


def imma_group_dots(codes, packed, warps):
    """CPU reconstruction of each 32-, 64-, 128- or 256-thread CTA from the PTX lane tables.

    Group is the batch dimension. Reconstruct the A, B and D registers
    independently of the dense dot-product oracle. Only the 16x32 @ 32x8
    integer operation itself uses a CPU matrix product.
    """
    m, groups, _ = codes.shape
    n = len(packed)
    if n > warps * 8:
        return torch.cat([imma_group_dots(codes, tile, warps)
                          for tile in packed.split(warps * 8)], -1)
    assert n == warps * 8
    lane = torch.arange(32)
    r, c = lane // 4, lane % 4
    # cp.async stores 16 bytes per lane, two rows per warp per iteration.
    t = torch.arange(32*warps)
    staged = torch.empty(groups, m*16, 16, dtype=torch.int8)
    src = codes.transpose(0, 1).reshape(groups, -1, 16)
    for i in range(0, m, warps * 2):
        addr = 16*i + t
        addr = addr[addr < 16*m]
        staged[:, addr ^ ((addr // 16 % 2) * 4)] = src[:, addr]
    weights = packed.view(torch.int32).view(warps, 8, groups, 8, 4).permute(2, 0, 1, 3, 4)
    sums = codes.sum(-1, dtype=torch.int32).T
    result = torch.empty(groups, m, n, dtype=torch.int32)
    for base in range(0, m, 16):
        token = base + r
        token8 = torch.where(token + 8 < m, token + 8, token)
        acc = torch.zeros(groups, warps, 16, 8, dtype=torch.int32)
        for h in range(4):
            words = weights[:, :, r, 4*(h % 2) + c]
            signed = center4(words.long() >> (4*(h // 2)))
            col = (4*h + c) ^ ((r % 2) * 4)
            low = staged[:, 16*token + col]
            high = staged[:, 16*token8 + col]
            for start in (0, 8):
                # a0,a1,a2,a3 = lower and upper tokens, then K+16.
                a = torch.stack((low[..., start:start+8], high[..., start:start+8]), dim=2)
                a = a.view(groups, 8, 4, 2, 2, 4).permute(0, 3, 1, 4, 2, 5).reshape(groups, 16, 32)
                b = signed[..., start:start+8].reshape(groups, warps, 8, 4, 2, 4)
                b = b.transpose(3, 4).reshape(groups, warps, 8, 32)
                acc += a[:, None].int() @ b.int().transpose(-2, -1)
        # A lane receives adjacent outputs for tokens r and r+8.
        d = acc.view(groups, warps, 2, 8, 4, 2).permute(0, 1, 3, 4, 2, 5)
        d = d.reshape(groups, warps, 32, 4)
        for j in range(4):
            row = token + (j // 2) * 8
            keep = row < m
            out = 8 * torch.arange(warps)[:, None] + 2*c[keep] + j % 2
            result[:, row[keep], out] = d[:, :, keep, j] + 8 * sums[:, None, row[keep]]
    return result


def ordered_projection(dots, codes, scale, offset, act_scale):
    """Two single-rounding FP32 FMAs per group, then scale and round to BF16."""
    fma = ctypes.CDLL("ucrtbase").fmaf
    fma.argtypes = [ctypes.c_float] * 3
    fma.restype = ctypes.c_float
    groups, m, n = dots.shape
    sums = codes.sum(-1).tolist()
    dots, scale, offset = dots.permute(1, 2, 0).tolist(), scale.tolist(), offset.tolist()
    output = torch.empty(m, n)
    for i in range(m):
        for j in range(n):
            acc = 0.
            for g in range(groups):
                x = fma(offset[j][g], sums[i][g], dots[i][j][g])
                acc = fma(scale[j][g], x, acc)
            output[i, j] = acc
    return output, (output * act_scale.float()[:, None]).bfloat16()


class Algebra(unittest.TestCase):
    def test_gqa16_query_rows_and_split_coverage(self):
        bm, bn, splits = prefill.BM_TOK, prefill.BLOCK_N, prefill.SPLITS
        self.assertEqual(bn % bm, 0)
        for p, n in ((0, 1), (0, 1024), (1, 64), (500, 200), (1024, 1024),
                     (2048, 35), (4095, 3), (15000, 16), (65537, 128),
                     (260000, 1024), (262143, 1)):
            begin = torch.arange(-(p % bm), n, bm)[:, None, None]
            r = torch.arange(bm*16)[None, None, :]
            kv = torch.arange(2)[None, :, None]
            token, head = begin + r // 16, kv * 16 + r % 16
            row = token * 32 + head
            live = ((token >= 0) & (token < n)).expand_as(row)
            # Build the independent layout by reshaping contiguous [T,32,128].
            data = torch.arange(n*32*128).view(n, 2, 16, 128)
            actual = row[live].sort().values[:, None]*128 + torch.arange(128)
            self.assertTrue(torch.equal(actual, data.view(-1, 128)))
            self.assertTrue(torch.equal(row // 32, token.expand_as(row)))
            self.assertTrue(torch.equal(row % 32 // 16, kv.expand_as(row)))
            limit = p + (begin.flatten() + bm).clamp_max(n)
            tiles = (limit + bn - 1) // bn
            edges = (tiles[:, None] * torch.arange(splits+1) // splits * bn).minimum(limit[:, None])
            self.assertTrue((edges[:, 0] == 0).all() and (edges.diff(dim=1) >= 0).all())
            self.assertTrue(torch.equal(edges[:, -1], limit))
            # Extending a final tile cannot change how earlier keys are grouped.
            self.assertTrue(torch.equal(tiles, (p + begin.flatten() + bm + bn - 1) // bn))

    def test_split_kv_softmax_merge(self):
        # Include empty leading partitions, very different local maxima, and
        # a partial causal tile. The numerator is unnormalized until the end.
        gen = torch.Generator().manual_seed(1616)
        for n in (3, 1061, 4097):
            scores = torch.randn(4, n, generator=gen) * 7 + torch.tensor([0., -300., 500., 10.])[:, None]
            scores[0] = 0.
            scores[1, max(1, n-3):] = -torch.inf
            values = torch.randint(-7, 8, (n, 128), generator=gen).float()
            top = torch.full((4,), -torch.inf)
            mass = torch.zeros(4)
            num = torch.zeros(4, 128)
            for split in range(prefill.SPLITS):
                lo = n * split // prefill.SPLITS
                hi = n * (split+1) // prefill.SPLITS
                part = scores[:, lo:hi]
                local = F.pad(part, (0, 1), value=-torch.inf).amax(1)
                prob = (part - torch.where(local.isfinite(), local, 0.)[:, None]).exp()
                origin = torch.maximum(top, local)
                safe = torch.where(origin.isfinite(), origin, 0.)
                a, b = (top - safe).exp(), (local - safe).exp()
                num = num*a[:, None] + (prob @ values[lo:hi])*b[:, None]
                mass = mass*a + prob.sum(1)*b
                top = origin
            actual = num / mass[:, None]
            expected = scores.double().softmax(1) @ values.double()
            torch.testing.assert_close(actual, expected.float(), atol=3e-6, rtol=1e-6)
            self.assertTrue(torch.equal(actual[0], values.mean(0)))

    def test_centered_nibble_identity(self):
        # Every combination of four nibbles exercises adjacent byte boundaries.
        u = (torch.arange(65536)[:, None] >> (4 * torch.arange(4))) & 15
        b = (u << (8 * torch.arange(4))).sum(1)
        mixed = b | ((0x0f0f0f0f - b) << 4)
        centered = center4(mixed).view(-1, 4).int()
        self.assertTrue(torch.equal(centered, u - 8))
        self.assertTrue(torch.equal(center4(mixed >> 4).view(-1, 4).int(), 7 - u))
        a = torch.arange(-127, 128, dtype=torch.int32)
        dot = centered[:16, :1] * a + 8 * a
        self.assertTrue(torch.equal(dot, torch.arange(16)[:, None] * a))
        STATS["centered_identity"] = dict(packed_quads=len(u), nibble_activation_pairs=dot.numel(),
                                          mismatches=0)

    def test_imma_m16n8k32_fragments(self):
        gen = torch.Generator().manual_seed(16832)
        counts = dict(group_int32=0, fp32=0, bf16=0)
        differences = 0
        for k in (4096, DIM, FFN):
            n, groups = (64 if k == DIM else 32), k // 256
            q = torch.randint(16, (n, groups, 256), dtype=torch.uint8, generator=gen)
            x = torch.randint(-127, 128, (STAGE, groups, 256), dtype=torch.int8, generator=gen)
            q[0].zero_()
            q[1].fill_(15)
            x[0].fill_(-127)
            x[1].fill_(127)
            packed = q[..., :128] | (q[..., 128:] << 4)
            sc = (torch.rand(n, groups, generator=gen) * .125).half()
            off = (torch.randn(n, groups, generator=gen) * 2 - 8).half()
            act = torch.rand(STAGE, generator=gen).half()
            # Independent uncentered per-token reference in native K order.
            ref = torch.stack([(q.int() * row.int()).sum(-1, dtype=torch.int32).T for row in x], 1)
            fp, bf = ordered_projection(ref, x, sc, off, act)
            for m, warps in product(build_ext.IMMA_M, (1, 2, 4, 8) if k == DIM else (1, 2, 4)):
                d = imma_group_dots(x[:m], packed, warps)
                differences += torch.count_nonzero(d != ref[:, :m]).item()
                self.assertEqual(differences, 0, (k, m, warps))
                actual, rounded = ordered_projection(d, x[:m], sc, off, act[:m])
                differences += torch.count_nonzero(actual.view(torch.int32) != fp[:m].view(torch.int32)).item()
                differences += torch.count_nonzero(rounded.view(torch.int16) != bf[:m].view(torch.int16)).item()
                self.assertEqual(differences, 0, (k, m, warps))
                counts["group_int32"] += d.numel()
                counts["fp32"] += actual.numel()
                counts["bf16"] += rounded.numel()
        STATS["cpu_imma_vs_serial"] = dict(k=[4096, DIM, FFN], m=[8, 12, 16, 24, 32],
                                           warps=[1, 2, 4], extra_warps_k6656=[8],
                                           elements=counts, bit_mismatches=differences)

    def test_long_global_cpu_stripes(self):
        """Exercise repeated full stripes and a final staged row at 4K and 262K."""
        from torch.nn.attention import SDPBackend, sdpa_kernel

        g = torch.Generator().manual_seed(262145)
        q = torch.randn(16, 128, generator=g).bfloat16()
        # Populate the CPU bank in chunks to bound the Q4 encoder workspace.
        bank = torch.empty(2, 262145, 128, dtype=torch.bfloat16)
        for i, dst in enumerate(bank.split(4096, dim=1)):
            k = torch.randn(dst[0].shape, generator=g)
            v = torch.empty_like(k).uniform_(-1, 1, generator=g)
            raw = torch.stack((k, v)).bfloat16()
            dst.copy_(raw if i < 2 or dst.size(1) == 1 else unpack_q4(*pack_q4(raw)))
        results = {}
        for p in (4096, 262144):
            actual = tiled_cpu(q, *bank, p, [0], True)
            with sdpa_kernel(SDPBackend.MATH):
                expected = F.scaled_dot_product_attention(q.float(), bank[0, :p+1].float(),
                                                         bank[1, :p+1].float())
            error = (actual.float() - expected).abs().max().item()
            self.assertLess(error, .002)
            results[str(p)] = error
        STATS["cpu_global_long_sdpa_max_abs_diff"] = results

    def check_global_fragments(self, q, k, v):
        """Reconstruct the two eight-head warps, including LDSM and MOVM."""
        lane = torch.arange(32)
        g, c = lane >> 2, lane & 3

        def matrix4(x, transposed):
            # Each lane addresses one eight-element row. The four 8x8
            # quadrants of A are ordered TL, BL, TR, BR in registers.
            if transposed:
                row, col = (lane & 7) + (lane >> 4)*8, (lane >> 3) & 1
            else:
                row, col = lane & 15, lane >> 4
            blocks = x.reshape(16, 2, 8)[row, col].view(2, 2, 8, 8)
            if transposed:
                blocks = blocks.transpose(-1, -2)
            return blocks.permute(1, 2, 0, 3).reshape(16, 16).float()

        dims = torch.arange(4)
        pairs = [(selector >> (4*i)) & 7 for selector in (0x6420, 0x7531) for i in range(4)]
        actual = torch.full_like(q.float(), torch.nan)
        for h in (0, 8):
            scores = torch.zeros(cuda.GTILE, 8)
            for j in range(0, 128, 16):
                # K is permuted by byte before decoding. Q is a contiguous uint2.
                keys = k[:, j:j+16].view(torch.int32)[:, pairs].view(torch.bfloat16)
                b = torch.full((16, 8), torch.nan)
                b[2*c[:, None] + torch.tensor([0, 1, 8, 9]), g[:, None]] = (
                    q[h+g[:, None], j + 4*c[:, None] + dims].float())
                for t in (0, 16):
                    scores[t:t+16] += matrix4(keys[t:t+16], False) @ b
            self.assertTrue(torch.equal(scores, k.float() @ q[h:h+8].float().T))
            prob = (scores / 1024 + .5).bfloat16()
            accum = torch.zeros(8, 16, 8)
            for t in (0, 16):
                b = torch.full((16, 8), torch.nan)
                for half in (0, 8):
                    # MOVM reads head g from the packed head pair in the
                    # source lanes for tokens 2c and 2c+1 of this octet.
                    packed = prob[t+half+g[:, None], 2*c[:, None] + torch.arange(2)]
                    src = 8*c + (g >> 1)
                    b[half+2*c, g] = packed[src, g & 1].float()
                    b[half+2*c+1, g] = packed[src+4, g & 1].float()
                self.assertTrue(torch.equal(b, prob[t:t+16].float()))
                for j in range(8):
                    accum[j] += matrix4(v[t:t+16, 16*j:16*j+16], True) @ b
            for j in range(8):
                for r in (0, 1):
                    for row in (g, g+8):
                        actual[h+2*c+r, 16*j+row] = accum[j, row, 2*c+r]
            self.assertTrue(torch.equal(actual[h:h+8], prob.float().T @ v.float()))

    def test_bf16_m16n8k16_fragments(self):
        """Check global K @ Q^T, V^T @ P and SWA Q @ K^T, P @ V."""
        rng = torch.Generator().manual_seed(16816)
        lane = torch.arange(32)
        g, c = lane >> 2, lane & 3
        # Exact, small integer products make an operand permutation detectable.
        q = torch.randint(-2, 3, (16, 128), generator=rng).bfloat16()
        k = torch.randint(-2, 3, (32, 128), generator=rng).bfloat16()
        v = torch.randint(-2, 3, (32, 128), generator=rng).bfloat16()
        self.check_global_fragments(q, k, v)
        # SWA retains all 16 heads in one warp.
        width = 32
        scores = torch.zeros(16, width)
        for j in range(0, 128, 16):
            a = torch.full((16, 16), torch.nan)
            b = torch.full((width, 16), torch.nan)
            keys = k[:width, j:j+16]
            for half in (0, 8):
                for pair in (0, 1):
                    col = 2*c + half + pair
                    for row in (g, g+8):
                        a[row, col] = q[row, j+col].float()
                    for row in range(0, width, 8):
                        b[row+g, col] = keys[row+g, col].float()
            scores += a @ b.T
        self.assertTrue(torch.equal(scores, q.float() @ k[:width].float().T))
        prob = (scores / 1024 + .5).bfloat16()
        actual = torch.full((16, 128), torch.nan)
        for j in range(0, 128, 16):
            d = torch.zeros(16, 16)
            for t in range(0, width, 16):
                a, b = (torch.full_like(d, torch.nan) for _ in range(2))
                for half in (0, 8):
                    for pair in (0, 1):
                        col = 2*c + half + pair
                        for row in (g, g+8):
                            a[row, col] = prob[row, t+col].float()
                            b[col, row] = v[t+col, j+row].float()
                d += a @ b
            for row in (g, g+8):
                for half in (0, 8):
                    col = 2*c + half
                    actual[row, j+col] = d[row, col]
                    actual[row, j+col+1] = d[row, col+1]
        self.assertTrue(torch.equal(actual, prob.float() @ v[:width].float()))
        STATS["bf16_fragment_layout"] = dict(lanes=32, heads=16, widths=[cuda.GTILE, 32],
                                              global_heads_per_warp=8, exact=True)

    def test_split_order_after_commit(self):
        """Compare each physical slot with the canonical M=1 order after committing ancestors."""
        rng = random.Random(41203)
        rows = 0
        for m in SUPPORTED_M:
            order = rng.sample(range(m), m)
            parents = [-1]*m
            for i in range(1, m):
                parents[order[i]] = rng.choice(order[:i])
            for bits, depths in (linear_layout(m), tree_layout(parents)):
                for i, mask in enumerate(bits):
                    path = sorted((j for j in range(m) if mask >> j & 1), key=depths.__getitem__)
                    self.assertEqual(path[-1], i)
                    for p in (0, 1, 15, 16, 31, 32, 127, 2032, 2041, 2047, 2048, 2049,
                              2200, 4093, 4096, 8187, 8192, 262144, 524288, 1048560):
                        end = p + len(path)
                        # Only the last tile and its predecessor may include staged rows
                        # in global attention. Check their split IDs even at the model limit.
                        for d, node in enumerate(path):
                            t = p + d
                            split = t // cuda.GTILE % cuda.SPLITS
                            self.assertEqual(split, (p + depths[node]) // cuda.GTILE % cuda.SPLITS)
                        for packed in ((True, False) if p <= 4096 else (False,)):
                            slots, live = tile_slots(p, path, packed)
                            stage = p if packed else WINDOW
                            physical = slots[live]
                            lut = torch.full((STAGE,), -1)
                            lut[path] = torch.arange(p, end)
                            actual = torch.where(physical >= stage, lut[(physical-stage).clamp_min(0)],
                                                 physical if packed else p-1-(p-1-physical) % WINDOW)
                            serial = torch.arange(end if packed else min(end, WINDOW))
                            if not packed:
                                serial = end-1-(end-1-serial) % WINDOW
                            self.assertTrue(torch.equal(actual, serial), (p, path, packed))
                            self.assertEqual(len(actual), end if packed else min(WINDOW, end))
                            rows += 1
        STATS["cpu_split_order"] = dict(layouts=["linear", "tree"], m=list(SUPPORTED_M),
                                        rows=rows, mismatches=0)

    def test_tiled_cpu_against_serial_m1(self):
        """Commit ancestors to independent CPU banks, then compare every BF16 bit."""
        gen = torch.Generator().manual_seed(523)
        rng = random.Random(41204)
        query = torch.randn(STAGE, 16, 128, generator=gen).bfloat16()
        counts = {}
        differences = 0
        for p, window in ((WINDOW-3, None), (4093, 8192), (8187, 8192), (12317, 8192), (253, 0)):
            packed = window is not None
            data = torch.randn(2, p + STAGE, 128, generator=gen).bfloat16()
            stage = p if packed else WINDOW
            prefix = data[:, :p].clone()
            physical = torch.full((2, stage+2*STAGE, 128), torch.nan, dtype=torch.bfloat16)
            physical[:, :p] = prefix
            raw = data[:, p:]
            if window == 0:
                # Include a group whose metadata changes on a second quantization.
                raw[1, :, :32] = -0.361328125
                raw[1, :, 0], raw[1, :, 1] = -3.046875, 0.96875
            physical[:, stage:stage+STAGE] = raw
            if packed:
                if p > window:
                    physical[:, window:p] = unpack_q4(*pack_q4(data[:, window:p]))
                    prefix[:, window:] = fractional_q4_qdq(prefix[:, window:], 32)
                view = stage + STAGE if window else stage
                physical[:, view:view+STAGE] = unpack_q4(*pack_q4(raw))
                serial_archive = fractional_q4_qdq(raw, 32)
                self.assertTrue(torch.equal(physical[:, view:view+STAGE].view(torch.int16),
                                            serial_archive.view(torch.int16)))
                self.assertFalse(torch.equal(raw, serial_archive))
            key = f"p={p},window={window}"
            counts[key] = 0
            for m in SUPPORTED_M:
                order = [m-1, *rng.sample(range(m-1), m-1)]
                if m > 16:
                    # The root in the second pass parents slot zero in the first.
                    order.remove(0)
                    order.insert(1, 0)
                parents = [-1]*m
                for i in range(1, m):
                    parents[order[i]] = order[i-1] if i <= 9 else rng.choice(order[:i])
                for masks, depths in (linear_layout(m), tree_layout(parents)):
                    for i, bits in enumerate(masks):
                        path = sorted((j for j in range(m) if bits >> j & 1), key=depths.__getitem__)
                        y = tiled_cpu(query[i], *physical, p, path, packed, window)
                        if packed:
                            accepted = raw[:, path].clone()
                            first_q4 = max(0, window - p)
                            if window == 0:
                                accepted = serial_archive[:, path]
                            elif first_q4 < len(path) - 1:
                                accepted[:, first_q4:-1] = serial_archive[:, path[first_q4:-1]]
                            serial = torch.cat((prefix, accepted), 1)
                        else:
                            serial = physical.clone()
                            for d, slot in enumerate(path[:-1]):
                                serial[:, (p+d) % WINDOW] = physical[:, stage+slot]
                            serial[:, stage] = physical[:, stage+i]
                        ref = tiled_cpu(query[i], *serial, p+depths[i], [0], packed)
                        self.assertTrue(torch.isfinite(y).all())
                        differences += torch.count_nonzero(y.view(torch.int16) != ref.view(torch.int16)).item()
                        self.assertEqual(differences, 0, (p, window, m, path))
                        counts[key] += y.numel()
        STATS["cpu_bf16_vs_serial"] = dict(m=list(SUPPORTED_M), elements=counts,
                                          layouts=["linear", "tree"], bit_mismatches=differences)

    def test_wide_split_schedule(self):
        """Follow the CTA's shared rows, pass order and FP32 split-output lifetime."""
        source = (HERE / "muse_262k_cuda.cu").read_text()
        for kind, splits in (("global_q4", "SPLITS"), ("swa_ring", "SWA_SPLITS")):
            launch = f"attention_{kind}_tree_m_b1_kernel<STAGE><<<dim3({splits}, 2),"
            self.assertIn(launch, source)
        self.assertNotIn("blockIdx.z", source[source.index("struct Tile {"):source.index("struct Best {")])
        stride = cuda.SPLITS * cuda.GTILE
        batch = cuda.GLOBAL_BATCH
        prefixes = (0, 31, 256, 1024, 2047, 4096, 8187, 8192, 12317, 262144, 524288)
        reads = rows = resumes = 0
        for m in range(17, STAGE + 1):
            width = native_rows(m)
            for p, window in product(prefixes, (0, 8192)):
                # Include padded, isolated queries in the launch. Reversed
                # chains force the root into the higher query group.
                depths = [*reversed(range(m)), *([0] * (width - m))]
                seen = []
                for s in range(cuda.SPLITS):
                    start = s * 32
                    if start >= p + width:
                        continue
                    proposals = s in {p//32 % cuda.SPLITS, (p+width-1)//32 % cuda.SPLITS}
                    limit = 3 if not proposals else 1 if window and p+width-1 > window else 2
                    groups = (width - 1)//batch + 1
                    direction, group = -1, groups - 1
                    # State is the next absolute tile index. A resumed pass must
                    # see every previous stripe exactly once, in ascending order.
                    partial, resident, base = {}, {}, start
                    while base < p + width:
                        left = (p + width - base + stride - 1)//stride
                        count = min(3, left) - int(limit < left <= 3)
                        final = count == left
                        self.assertTrue(1 <= count <= (limit if final else 3))
                        tiles = [base+j*stride for j in range(count)]
                        seen.extend(t for t in tiles if t < p)
                        for turn in range(groups):
                            if turn:
                                group += direction
                            self.assertTrue(0 <= group < groups)
                            for cand in range(group*batch, min(width, (group+1)*batch)):
                                last = p + depths[cand]
                                if start > last:
                                    continue
                                if base == start:
                                    state = start
                                elif turn:
                                    state = partial.pop(cand)
                                    resumes += 1
                                else:
                                    state = resident.pop(cand)
                                for t in tiles:
                                    if t <= last:
                                        self.assertEqual(state, t)
                                        state += stride
                                if final:
                                    self.assertEqual(state, start + ((last-start)//stride + 1)*stride)
                                    rows += 1
                                elif turn < groups - 1:
                                    partial[cand] = state
                                else:
                                    resident[cand] = state
                        direction *= -1
                        base += count * stride
                    self.assertFalse(partial or resident)
                self.assertEqual(sorted(seen), list(range(0, p, 32)))
                reads += len(seen)
                # Both query passes see the same ring tile. Validate the
                # physical ring loader and candidate coverage separately.
                ring_tiles = min(WINDOW//32, (p+width+31)//32)
                loaders = [i for t in range(512) for i in range(t, 32*16, 512)]
                self.assertEqual(sorted(loaders), list(range(32*16)))
                self.assertEqual(sorted(c for w in range(16) for c in range(w, width, 16)),
                                 list(range(width)))
                for d in depths:
                    active = min(cuda.SPLITS, (p+d+32)//32)
                    self.assertEqual(active, len(range(0, min(p+d+1, stride), 32)))
                    swa = (min(p+d+1, WINDOW)+31)//32
                    self.assertEqual(swa, min(WINDOW//32, (p+d+32)//32))
                    self.assertLessEqual(swa, ring_tiles)
        self.assertGreater(resumes, 0)
        STATS["wide_schedule"] = dict(prefixes=prefixes, windows=[0, 8192], physical_global_tiles=reads,
                                      split_rows=rows, partial_resumes=resumes, duplicate_kv_tiles=0, grid_z=1)

    def test_global_pair_order(self):
        # Match the two 128-bit loads, B4 staging writes and Q4 byte_perm.
        pairs = torch.arange(64).view(8, 8)
        expected = pairs[:, [0, 2, 4, 6, 1, 3, 5, 7]]
        x, y = pairs.chunk(2, -1)
        confirmed = torch.stack((x[:, 0], x[:, 2], y[:, 0], y[:, 2],
                                 x[:, 1], x[:, 3], y[:, 1], y[:, 3]), 1)
        staged = torch.empty(64, dtype=torch.long)
        lane = torch.arange(32)
        offset = (lane >> 2) * 8 + (lane & 3)
        staged[offset], staged[offset+4] = lane*2, lane*2+1
        self.assertTrue(torch.equal(confirmed, expected))
        self.assertTrue(torch.equal(staged.view(8, 8), expected))
        self.assertEqual([int(x) for selector in ("0246", "1357") for x in selector],
                         expected[0].tolist())

    def test_m16n8k8_tf32_fragments(self):
        """Reconstruct each PTX operand, including the QK-D to PV-B shuffles.

        The integer multiples of powers of two keep every product and sum exact.
        P is a distinct marker per (token, head), without softmax approximation.
        """
        rng = torch.Generator().manual_seed(1688)
        prob = (torch.arange(256).view(32, 8) + 1).float() / 256
        v = (torch.randint(-127, 128, (32, 128), generator=rng).float() / 128).bfloat16()
        words = v.view(torch.int32)
        lane = torch.arange(32)
        g, c = lane >> 2, lane & 3
        src = c * 4 + (g >> 1)
        self.assertEqual(len(set(((68*g + c) % 32).tolist())), 32)
        self.assertEqual(len(set(((72*c + g) % 32).tolist())), 32)
        accum = torch.zeros(8, 16, 8)
        for start in (0, 16):
            # BF16 m16n8k16 result D registers for K @ Q^T.
            scores = torch.stack([prob[start + g + 8*(i//2), 2*c + i%2] for i in range(4)], 1)
            for i in range(2):
                first = start + 8*i
                # TF32 B has rows c,c+4 and column g. The shuffles read the
                # source lane for head pair g//2, then select by g's parity.
                b = torch.full((8, 8), float("nan"))
                a = torch.zeros(8, 16, 8, dtype=torch.int32)
                for half in (0, 1):
                    t = c + 4*half
                    b[t, g] = scores[src + 16*half, 2*i + (g & 1)]
                    # TF32 A registers a0,a1,a2,a3 correspond to two
                    # adjacent BF16 dimensions at each of the two tokens.
                    u = words[(first+t)[:, None], g[:, None] + 8*torch.arange(8)].T
                    a[:, g, t] = u << 16
                    a[:, g+8, t] = u & -65536
                self.assertTrue(torch.equal(b, prob[first:first+8]))
                accum += a.view(torch.float32) @ b
        # D registers 0,2 and 1,3 become float2 stores to adjacent dimensions.
        actual = torch.full((8, 64, 2), float("nan"))
        for j in range(8):
            for r in (0, 1):
                h = 2*c + r
                actual[h, 8*j+g] = torch.stack((accum[j, g, h], accum[j, g+8, h]), 1)
        expected = prob.T @ v.float()
        torch.testing.assert_close(actual.flatten(1), expected, atol=0, rtol=0)
        STATS["tf32_fragment_layout"] = dict(lanes=32, heads=8, tokens=32, dims=128,
                                             max_abs_diff=0., exact=True)

    def test_gemm_activation_pairs(self):
        """Exercise the small DP4A kernels' 8-lane integer butterfly."""
        rng = torch.Generator().manual_seed(4096)
        lanes = torch.arange(8)
        for m in (2, 4, 6):
            x = torch.randint(-127, 128, (m, 6, 256), generator=rng)
            w = torch.randint(0, 16, (6, 256), generator=rng)
            expected = (x * w).sum(-1)
            pairs = x.view(m, 3, 2, 16, 16)
            history = []
            for pair in range(3):
                for j in (0, 1):
                    weights = w[2*pair+j].view(16, 16)
                    products = pairs[:, pair, j] * weights
                    d = products.view(m, 2, 8, 16).sum((1, 3))
                    for stride in (4, 2, 1):
                        for i in range(min(m, stride)):
                            local = send = d[i]
                            if i + stride < m:
                                other = d[i+stride]
                                send = torch.where((lanes & stride).bool(), local, other)
                                local = torch.where((lanes & stride).bool(), other, local)
                            d[i] = local + send[lanes ^ stride]
                    history.append(d[0, :m].clone())
            self.assertTrue(torch.equal(torch.stack(history, 1), expected))

    def test_fp16_metadata_round_trip(self):
        gen = torch.Generator().manual_seed(6214)
        whole = torch.randn(2, 4096, 128, generator=gen) * torch.logspace(-8, 2, 4096)[None, :, None]
        whole[:, :6] = torch.tensor([0., 1., -3., 1e-9, -1e-7, 44.])[:, None]
        # Exact half ties, irregular offsets, singletons, subnormal scales.
        whole[:, 6] = torch.tensor([0., 15., .5, 1.5, 2.5, 3.5, 14.5, 7.5]).repeat(16)
        whole[:, 7, 1:] = 0
        whole[:, 8] = -0.361328125
        whole[:, 8, 0], whole[:, 8, 1] = -3.046875, 0.96875
        for dtype in (torch.bfloat16, torch.float32):
            x = whole.to(dtype)
            codes, meta = pack_q4(x)
            self.assertEqual(codes.shape, (2, 4096, 64))
            self.assertEqual(meta.shape, (2, 4096, 8))
            self.assertEqual((codes.dtype, meta.dtype), (torch.uint8, torch.float16))
            self.assertEqual(codes[0, 6, :4].tolist(), [0xf0, 0x20, 0x42, 0x8e])
            actual = unpack_q4(codes, meta, dtype)
            want = fractional_q4_qdq(x, 32)
            self.assertTrue(torch.equal(want.view(torch.uint8), actual.view(torch.uint8)))
            diff = (actual.float() - want.float()).abs().max().item()
            self.assertEqual(diff, 0.)
            STATS[str(dtype)] = dict(elements=x.numel(), max_abs_diff=diff, bitwise_equal=True)
            if dtype == torch.bfloat16:
                # Negative control. The first round trip changes 0.96875 to
                # 0.97265625. Repacking changes both scale and offset.
                q2, z2 = pack_q4(actual)
                again = unpack_q4(q2, z2)
                self.assertEqual((actual[0, 8, 2].item(), again[0, 8, 2].item()),
                                 (-0.369140625, -0.3671875))
                self.assertFalse(torch.equal(meta[0, 8], z2[0, 8]))
                STATS["repack_negative_control"] = dict(
                    elements=x.numel(), changed_code_bytes=(codes != q2).sum().item(),
                    changed_fp16_fields=(meta.view(torch.int16) != z2.view(torch.int16)).sum().item(),
                    changed_bf16_values=(actual.view(torch.int16) != again.view(torch.int16)).sum().item())

    def test_every_ring_position(self):
        ring = [-1] * (WINDOW + STAGE)
        # Induction on P. Only the oldest token may be evicted at each step.
        for p in range(262145):
            slot = p & 2047
            if ring[slot] != (p - WINDOW if p >= WINDOW else -1):
                self.fail(f"overwrite at {p}")
            if p and ring[(p-1) & 2047] != p-1:
                self.fail(f"lost last token at {p}")
            ring[WINDOW + (p % STAGE)] = p
            ring[slot] = ring[WINDOW + (p % STAGE)]
        p = torch.arange(262145)
        for d in range(STAGE):
            first = (p+d+1-WINDOW).clamp_min(0)
            self.assertTrue(torch.equal(p-first, p.clamp_max(WINDOW-d-1)))
            self.assertTrue(torch.equal(first & 2047, first.remainder(WINDOW)))
            self.assertTrue(torch.equal((p+d) & 2047, (p+d).remainder(WINDOW)))
        STATS["prefixes_checked"] = p.numel()

    def test_tree_and_commit(self):
        rng = random.Random(8192)
        for p in (0, 1, 2032, 2041, 2047, 2048, 2049, 2200, 65535, 262144, 524288):
            ring = [None] * (WINDOW + STAGE)
            for i in range(max(0, p-WINDOW), p):
                ring[i & 2047] = i
            before = ring[:WINDOW]
            order = rng.sample(range(STAGE), STAGE)
            parents = [-1]*STAGE
            for i in range(1, STAGE):
                parents[order[i]] = rng.choice(order[:i])
            bits, depths = tree_layout(parents)
            self.assertEqual(_validate_layout(bits, depths), tuple(bits))
            for slot in range(STAGE):
                ring[WINDOW + slot] = -(1+slot)
                self.assertEqual(before, ring[:WINDOW])
            for row, mask in enumerate(bits):
                path = sorted((i for i in range(STAGE) if mask >> i & 1), key=depths.__getitem__)
                self.assertEqual([depths[i] for i in path], list(range(depths[row]+1)))
                expected = list(range(max(0, p+len(path)-WINDOW), p)) + [-(i+1) for i in path]
                actual = [ring[t & 2047] for t in range(max(0, p+depths[row]+1-WINDOW), p)]
                actual.extend(ring[WINDOW+s] for s in path)
                self.assertEqual(actual, expected)
                # Reconstruct both possible partial tiles using the CUDA mapping.
                width = cuda.GTILE
                for base in range(p // width * width, p + len(path), width):
                    prefix = max(0, min(width, p-base))
                    buf = ((base // (width*cuda.SPLITS)) & 1) * width
                    stage = 2*width
                    tile = [None]*(stage+STAGE)
                    for node, depth in enumerate(depths):
                        if (p+depth) // width == base // width:
                            tile[stage+node] = ring[WINDOW+node]
                    tile[buf:buf+prefix] = range(base, base+prefix)
                    for t in range(base, min(p+len(path), base+width)):
                        ix = buf + t - base if t < p else stage + path[t-p]
                        self.assertEqual(tile[ix], t if t < p else -(path[t-p]+1))
            slots = bytes(order)
            for n in range(STAGE + 1):
                after = ring.copy()
                for i in range(n):
                    after[(p+i) & 2047] = ring[WINDOW + slots[i]]
                want = (list(range(max(0, p-WINDOW), p)) + [-1-s for s in order[:n]])[-WINDOW:]
                self.assertEqual([after[t & 2047] for t in range(max(0, p+n-WINDOW), p+n)], want)
                self.assertEqual(ring[WINDOW:], after[WINDOW:])

    def test_model_and_vram(self):
        # The metadata-only path never opens a weight shard, even for its header.
        ckpt = runner.MODEL
        config = json.loads((ckpt / "config.json").read_text())["text_config"]
        self.assertEqual(config["layer_types"], (["sliding_attention"] * 3 + ["full_attention"]) * 13)
        self.assertEqual(config["layer_rope_theta"], [500000., 500000., 500000., 0] * 13)
        self.assertEqual([config[k] for k in ("max_position_embeddings", "num_attention_heads",
                                               "num_key_value_heads", "head_dim", "sliding_window")],
                         [1048576, 32, 2, 128, 2048])
        total = 64 * 4
        if os.environ.get("MUSE_262K_METADATA_ONLY") == "1":
            index = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
            quant = json.loads((ckpt / "packed_quant_config.json").read_text())["language_model"]
            h, v, f = (config[k] for k in ("hidden_size", "vocab_size", "intermediate_size"))
            q, kv = (config[k] * config["head_dim"] for k in ("num_attention_heads", "num_key_value_heads"))
            widths = {"lm_head": v, "embed_tokens": v, "self_attn.q_proj": q, "self_attn.k_proj": kv,
                      "self_attn.v_proj": kv, "self_attn.gate_proj": q, "self_attn.o_proj": q,
                      "mlp.down_proj": f, "mlp.up_proj": f, "mlp.gate_proj": f}
            matrices = 0
            for name in index:
                if not name.startswith(("lm_head.", "model.language_model.")):
                    continue
                if name.endswith("norm.weight"):
                    total += h * 4
                if name.endswith(".weight_packed"):
                    module = name.removesuffix(".weight_packed")
                    for suffix in (".weight_scale", ".weight_offset"):
                        self.assertIn(module + suffix, index)
                    elements = h * next(w for key, w in widths.items() if module.endswith(key))
                    total += elements // 2 + 4 * (elements // quant["group_size"])
                    matrices += 1
            self.assertEqual(matrices, quant["num_modules"])
            STATS["weight_accounting"] = "JSON index and packed layout only"
        else:
            for shard in ckpt.glob("model-*.safetensors"):
                with shard.open("rb") as f:
                    header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
                for name, desc in header.items():
                    if name.startswith(("lm_head.", "model.language_model.")):
                        start, end = desc["data_offsets"]
                        total += (end-start) * (2 if name.endswith("norm.weight") else 1)
        for n, hybrid, budget in ((262144, 1165918208, 15.5), (524288, 2256437248, 16.6)):
            s = storage(n)
            self.assertEqual(s["model_bytes"], total)
            self.assertEqual(s["swa_bytes"], 83066880)
            self.assertEqual(s["global_bf16_bytes"], 13*2*STAGE*2*128*2)
            self.assertEqual(s["global_q4_bytes"], 13*2*(n+STAGE)*2*(64+8*2))
            self.assertEqual(s["kv_bytes"], 83066880 + s["global_bf16_bytes"] + s["global_q4_bytes"])
            self.assertEqual(storage(n, bf16_window=8192)["global_bytes"], hybrid)
            self.assertLess(s["persistent_bytes"]/GIB, budget)
            self.assertEqual(s["persistent_bytes"], total + s["kv_bytes"] + s["scratch_bytes"])
            STATS[str(n)] = {**s, "persistent_gib": s["persistent_bytes"]/GIB}
        for n in (1, 31, 32, 1048576):
            self.assertEqual(cache_layout(n)[1][2][0][-2], n + STAGE)
        for invalid in (0, 1048577):
            with self.assertRaises(ValueError):
                cache_layout(invalid)


def controller(p=2047, taps=TAPS, save_logits=True):
    spec = object.__new__(MuseGlimmer262KSpecEngine)
    spec.device = torch.device("cpu")
    spec.max_seq_len, spec.supported_m = 2200, SUPPORTED_M
    spec._position, spec._pending, spec._pending_masks = p, 0, None
    spec.pos_buf = torch.tensor([p], dtype=torch.int32)
    spec._sample_state = torch.zeros(8, dtype=torch.int32)
    spec.set_sampling(seed=0)
    spec._position_dirty = False
    spec._tokens = torch.zeros(STAGE, dtype=torch.int64)
    spec._mask = torch.zeros(STAGE, dtype=torch.int32)
    spec._self_bits = mask_tensor(1 << i for i in range(STAGE))
    spec._depth = torch.zeros(STAGE, dtype=torch.int32)
    spec._logits = torch.zeros(STAGE, 20)
    spec.taps, spec.save_logits = taps, save_logits
    spec._tap_index = {i: k for k, i in enumerate(taps)}
    spec._hidden = torch.zeros(STAGE, len(taps), DIM, dtype=torch.bfloat16)
    spec._ids = torch.arange(STAGE)
    spec.ring = tuple(torch.arange(WINDOW + STAGE).view(1, 1, -1, 1) for _ in range(2))
    spec.bf16_window, spec.q4_cap = 2200, 0
    spec.packed = tuple(torch.arange(2200 + STAGE).view(1, 1, -1, 1) for _ in range(2))
    spec.packed += tuple(torch.zeros(1, 1, 1, 1) for _ in range(4))
    spec.graphs = {m: Mock() for m in SUPPORTED_M}
    spec._native_graphs = {}
    spec._imma_warps = cuda.get_imma_small_n_warps()
    spec._down_warps = cuda.get_imma_down_warps()
    spec._imma_config = cuda.get_imma_v6_config()
    return spec


def reference_prefix(scores, temperature, p, k):
    """Independent full sort and double softmax, including stable ties."""
    order = torch.argsort(scores, descending=True, stable=True)
    if k:
        order = order[:k]
    prob = torch.softmax(scores[order].double() / temperature, 0)
    if p < 1.:
        length = int(torch.searchsorted(prob.cumsum(0), torch.tensor(p, dtype=torch.double))) + 1
        order, prob = order[:length], prob[:length]
    return order, prob / prob.sum()


class Sampling(unittest.TestCase):
    def test_gumbel_endpoints(self):
        # Probe both sides of the transition to complementary midpoints,
        # including the largest words that convert to float(2**32).
        src = (HERE / "muse_262k_cuda.cu").read_text()
        begin = src.index("__device__ __forceinline__ float gumbel(")
        body = src[begin:src.index("struct Noisy", begin)].replace("__device__ __forceinline__", "")
        with host_dll('#include <cmath>\n#include <cstdint>\nextern "C" __declspec(dllexport) ' + body) as lib:
            lib.gumbel.argtypes, lib.gumbel.restype = [ctypes.c_uint32], ctypes.c_float
            for r in (0, 1, 0x7fffffff, 0xffefffff, 0xfff00000, 0xffffff80, 0xfffffffe, 0xffffffff):
                result = lib.gumbel(r)
                self.assertTrue(math.isfinite(result))
                self.assertAlmostEqual(result, -math.log(-math.log((r + .5) / 2**32)), delta=3e-6)

    def test_controls_and_replay(self):
        spec = controller()
        state = spec._sample_state
        address = state.data_ptr()
        self.assertEqual(state.tolist(), [0, 0x3f800000, 0, 0, 0, 0, 0, 0])
        self.assertEqual(state.untyped_storage().nbytes(), 32)
        graph = spec._graph(7)
        seed = 0xFEDCBA9887654321
        self.assertEqual(spec.set_sampling(.5, .75, 256, (1 << 70) + seed), seed)
        self.assertEqual((spec.temperature, spec.top_p, spec.top_k, spec.seed), (.5, .75, 256, seed))
        self.assertEqual(state.view(torch.uint32).tolist(),
                         [0x40000000, 0x3f400000, 256, 0x87654321, 0xfedcba98, 0, 0, 0])
        before = state.clone()
        for key, values in (("temperature", [-1., -math.inf, math.nan, math.inf]),
                            ("top_p", [0., -.01, 1.01, math.nan, math.inf, -math.inf]),
                            ("top_k", [-1, 257, 1.0, True, "4"])):
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    spec.set_sampling(**{key: value})
                self.assertTrue(torch.equal(state, before))
                self.assertEqual(spec.seed, seed)
        self.assertEqual(spec.set_sampling(seed=-1), 2**64 - 1)
        self.assertEqual(state.tolist(), [0, 0x3f800000, 0, -1, -1, 0, 0, 0])
        with patch.object(engine.secrets, "randbits", return_value=seed) as bits:
            self.assertEqual(spec.set_sampling(1.), seed)
            bits.assert_called_once_with(64)
        for temp in (5e-324, 1e-50, 1e200):
            spec.set_sampling(temp, 1e-100, seed=0)
            inv, p = state[:2].view(torch.float32).tolist()
            self.assertTrue(0. < inv < math.inf and 0. < p <= 1.)
        self.assertIs(spec._sample_state, state)
        self.assertEqual(spec._sample_state.data_ptr(), address)
        self.assertIs(spec._graph(7), graph)
        self.assertFalse(torch.cuda.is_initialized())

    def test_philox_counters_and_gumbel(self):
        # Random123 Philox4x32-10 known-answer vectors.
        philox = cuda._philox4x32_10
        self.assertEqual(philox(0, 0, 0, 0, 0), (0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8))
        self.assertEqual(philox(2**64-1, *([2**32-1]*4)),
                         (0x408f276d, 0x41c83b0e, 0xa20bc7c6, 0x6d5451fd))
        self.assertEqual(philox(0x299f31d0a4093822, 0x243f6a88, 0x85a308d3, 0x13198a2e, 0x03707344),
                         (0xd16cfe09, 0x94fdcceb, 0x5001e420, 0x24126ea1))
        spec = controller()
        scores = torch.tensor([1.5, 0., .25, -1., .75, -.25, .75, -.5, -.75])
        for seed, pos, row, pre in product((0, 1, 1 << 63), (0, 17, 524288), (0, 1, 31), (0, 1)):
            spec.set_sampling(1., seed=seed)
            spec._sample_state[5] = pos
            words = [w for j in range(3) for w in philox(seed, pos, row, j, pre)]
            race = [y - math.log(-math.log((w + .5) / 2**32)) for y, w in zip(scores.tolist(), words)]
            args = (scores, spec._sample_state, 42 if pre else pos, row, bool(pre))
            actual = cuda._sample_cpu(*args)
            self.assertEqual(actual, race.index(max(race)))
            self.assertEqual(cuda._sample_cpu(*args), actual)

    def test_distributions(self):
        # Deterministic sample sequence. For <= 8 degrees of freedom, 35
        # exceeds the 99.99th percentile. Also check excluded IDs exactly.
        scores = torch.tensor([.1, -.6, 1., .45, -.9, .2, .2, -1.2, .75])
        spec = controller()
        stats = {}
        draws = 32768
        for name, temp, p, k in (("temp1", 1., 1., 0), ("temp0.5", .5, 1., 0),
                                 ("top_k", 1.5, 1., 4), ("top_p", 1., .80, 0),
                                 ("combined", 1., .70, 5)):
            with self.subTest(case=name):
                spec.set_sampling(temp, p, k, 0xABCD12345678EF00)
                order, prob = reference_prefix(scores, temp, p, k)
                actual = torch.bincount(torch.tensor([
                    cuda._sample_cpu(scores, spec._sample_state, pos, 7) for pos in range(draws)
                ]), minlength=len(scores))
                self.assertEqual(int(actual[order].sum()), draws)
                expected = draws * prob
                self.assertGreater(float(expected.min()), 5.)
                chi2 = float(((actual[order] - expected).square() / expected).sum())
                self.assertLess(chi2, 35.)
                stats[name] = dict(draws=draws, df=len(order)-1, chi2=chi2, retained=order.tolist())
        STATS["sampling_chi_square"] = stats

    def test_tree_joint_distribution(self):
        # The draft is fixed before the first draw. Tokens 0 and 2 have
        # children in this tree. A miss consumes the root and starts a new
        # cycle at the next position, where the sampled token becomes root.
        spec = controller()
        spec.set_sampling(1., seed=0xA117EEDDCCEEC0DE)
        root = torch.tensor([.5, -.25, .125])
        successors = torch.tensor([[.1, -.4, .6], [-.5, .25, .2], [.5, .1, -.4]])
        rows = tuple(successors.unbind())
        draws = 32768
        counts = [0] * 9
        for pos in range(0, 2 * draws, 2):
            first = cuda._sample_cpu(root, spec._sample_state, pos, 0)
            row = (1, 0, 2)[first]
            second = cuda._sample_cpu(rows[first], spec._sample_state, pos + int(row == 0), row)
            counts[3 * first + second] += 1
        joint = root.double().softmax(0)[:, None] * successors.double().softmax(1)
        expected = joint.flatten() * draws
        chi2 = float(((torch.tensor(counts) - expected).square() / expected).sum())
        self.assertLess(chi2, 35.)
        STATS["sampling_tree_joint"] = dict(draws=draws, df=8, chi2=chi2, counts=counts)

    def test_crowded_bins_and_ties(self):
        spec = controller()
        seed = 0xFFFFFFFF00000007
        # All of these scores share bin 1023. Highest scores occur after
        # slot 512. Ties cross multiple groups of 128 vocabulary indices.
        same_bin = torch.cat((torch.full((701,), -.002), torch.full((383,), .003),
                              torch.full((91,), .006), torch.tensor([-.0, .0])))
        for scores, p, k in ((same_bin, 1., 256), (same_bin, .68, 150),
                             (torch.zeros(VOCAB), 1., 256), (torch.full((700,), -19.), .5, 2)):
            spec.set_sampling(1., p, k, seed)
            order, prob = reference_prefix(scores, 1., p, k)
            for pos in range(32):
                word = cuda._philox4x32_10(seed, pos, 2, 0xffffffff, 0)[0]
                u = (word + .5) / 2**32
                i = int(torch.searchsorted(prob.cumsum(0), torch.tensor(u, dtype=torch.double)))
                self.assertEqual(cuda._sample_cpu(scores, spec._sample_state, pos, 2), int(order[i]))
        # Large nuclei use restricted Gumbel-Max. Check the winner against
        # the full-sort oracle, including partial admission of boundary ties.
        for scores, p in ((same_bin, .25), (same_bin, .87), (torch.zeros(1024), .5),
                          (torch.linspace(-3., 3., 2048), .91)):
            spec.set_sampling(1., p, 0, seed)
            order, _ = reference_prefix(scores, 1., p, 0)
            for pos in range(16):
                words = [w for j in range((len(scores)+3)//4)
                         for w in cuda._philox4x32_10(seed, pos, 7, j, 0)]
                noise = -torch.log(-torch.log((torch.tensor(words, dtype=torch.double) + .5) / 2**32))
                expected = order[(scores[order] + noise[order]).argmax()]
                self.assertEqual(cuda._sample_cpu(scores, spec._sample_state, pos, 7), int(expected))
        # At extreme inverse temperature, equal maxima must still sample.
        scores = torch.tensor([-20., -11., -11., -19.])
        for p, k in ((1., 0), (.75, 0), (1., 3)):
            spec.set_sampling(1e-40, p, k, seed)
            self.assertEqual({cuda._sample_cpu(scores, spec._sample_state, i) for i in range(64)}, {1, 2})
        spec.set_sampling(0., .1, 1, seed)
        self.assertEqual(cuda._sample_cpu(scores, spec._sample_state), 1)

    def test_prefill_sampling(self):
        spec = controller()
        raw = torch.linspace(-1., 1., 20).view(1, 1, -1)
        logits = torch.tanh(raw.reshape(-1) * .05) * 20.
        spec._kv = ()
        spec.engine = SimpleNamespace(norm_weight=None, output_multiplier=1., softcap=20.,
                                      lm_head=SimpleNamespace(forward=lambda _: raw))
        with patch("torch.cuda.device", return_value=nullcontext()), \
                patch.object(engine, "run_chunk", return_value=torch.ones(1, 1, DIM)):
            for temp, p, k in ((0., .5, 4), (1., 1., 0), (.7, .9, 7)):
                spec.set_sampling(temp, p, k, 19)
                full = spec.prefill_with_taps(range(13))[0]
                spec.prefill_with_taps(range(7))
                self.assertEqual(int(spec._sample_state[5]), 7 if temp else 0)
                first = spec.prefill_suffix_with_taps(range(7, 13), 7)[0]
                self.assertEqual(int(spec._sample_state[5]), 13 if temp else 0)
                self.assertEqual(first, full)
                self.assertEqual(first, cuda._sample_cpu(logits, spec._sample_state, is_prefill=True))
                self.assertTrue(torch.equal(spec.logits[0], logits))
            # Exercise the six-argument prefill call without creating a device.
            fake = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16)
            spec.engine.lm_head.forward = lambda _: SimpleNamespace(reshape=lambda *_: fake)
            spec.engine.output_multiplier = 0.19611613513818404
            seen = []
            def head(x, saved, ids, state, pos, prefill_flag):
                self.assertIs(x, fake)
                self.assertIs(saved, spec.logits_buf if spec.save_logits else None)
                self.assertIs(state, spec._sample_state)
                self.assertIsNone(pos)
                self.assertIs(prefill_flag, True)
                seen.append((int(spec.pos_buf[0]), int(state[5])))
                ids.fill_(8)
            with patch.object(cuda, "softcap_argmax_m_b1", side_effect=head):
                self.assertEqual(spec.prefill_with_taps(range(4))[0], 8)
                spec.save_logits = False
                self.assertEqual(spec.prefill_suffix_with_taps([1, 3], 4)[0], 8)
            self.assertEqual(seen, [(13, 4), (4, 6)])
        self.assertFalse(torch.cuda.is_initialized())


class Controller(unittest.TestCase):
    def test_mask_formats_and_high_bit_paths(self):
        self.assertEqual(NATIVE_M, (1, 2, 4, 6, 8, 12, 16, 24, 32))
        self.assertEqual(SUPPORTED_M, tuple(range(1, 33)))
        for bad in (0, -1, 33):
            with self.assertRaises(ValueError):
                linear_layout(bad)
        for parents in ([], [-1]*2, [-1, 2, 1], list(range(-1, 32))):
            with self.assertRaises(ValueError):
                tree_layout(parents)
        for m in SUPPORTED_M:
            # A reversed chain puts the root in bit 31 and reaches across
            # the z-grid boundary in both query and staged-node indexing.
            parents = [*range(1, m), -1]
            masks, depths = tree_layout(parents)
            self.assertEqual(masks[0], (1 << m) - 1)
            self.assertEqual(masks[-1], 1 << (m - 1))
            signed = mask_tensor(masks)
            self.assertEqual(signed.dtype, torch.int32)
            self.assertEqual(_validate_layout(signed.tolist(), depths), tuple(masks))
            if m == 32:
                self.assertEqual((signed[0].item(), signed[-1].item()), (-1, -(1 << 31)))
            tokens, _, depth = runner.inputs(range(m), parents, "cpu")
            spec = controller()
            formats = [signed]
            if m <= 16:
                formats.append(torch.tensor(masks, dtype=torch.uint16))
            else:
                with self.assertRaises(ValueError):
                    spec.verify_step(tokens, signed.to(torch.uint16), depth)
            for bits in formats:
                spec.verify_step(tokens, bits, depth)
                self.assertEqual(spec._pending_masks, tuple(masks))
                self.assertTrue(torch.equal(spec._mask[:m], signed))
                with patch.object(cuda, "kv_commit_262k_b1") as host:
                    spec.commit_tree(reversed(range(m)))
                    self.assertEqual(host.call_args.args[-1], list(reversed(range(m))))
            if m > 1:
                with self.assertRaises(ValueError):
                    spec.verify_step(tokens, signed ^ 1, depth)
        STATS["mask_widths"] = dict(uint16=list(range(1, 17)), int32=list(SUPPORTED_M),
                                     high_bit_root=True, mismatches=0)

    def test_commit_tree_gpu(self):
        """Exercise the real controller with an in-memory stand-in for the two launches."""
        def commit(ring, packed, pos, slots, count, advance, *, capacity):
            # The stand-in alone inspects CPU values. Cover both layouts,
            # partial paths, a ring wrap, a short vector and an empty path.
            p, n = int(pos.numpy()[0]), int(count.numpy().reshape(-1)[0])
            cap = packed[0].size(2) - STAGE
            self.assertEqual(capacity, cap)
            if not 0 < n <= min(len(slots), STAGE) or not 0 <= p <= cap - n:
                return
            src = slots[:n].long()
            if ((src < 0) | (src >= STAGE)).numpy().any():
                return
            dst = torch.arange(p, p + n)
            for bank, index in ((ring, dst % WINDOW), (packed[:2], dst)):
                for t in bank:
                    t.index_copy_(2, index, t[:, :, -STAGE:].index_select(2, src))
            if advance:
                pos.add_(n)

        def no_read(*args, **kwargs):
            raise AssertionError("commit performed host readback or path validation")

        with patch.object(cuda, "kv_commit_262k_gpu_b1", side_effect=commit) as native:
            for m in SUPPORTED_M:
                spec = controller()
                args = runner.inputs(range(m), [*range(1, m), -1], "cpu")
                spec.verify_step(*args)
                slots = torch.full((STAGE,), -1, dtype=torch.int32)
                slots[:m] = torch.arange(m-1, -1, -1)
                count = torch.tensor([m], dtype=torch.int32)
                with patch.object(torch.Tensor, "item", no_read), patch.object(torch.Tensor, "tolist", no_read), \
                        patch.object(spec, "_check_commit", no_read):
                    spec.commit_tree_gpu(slots, count, host_count=m)
                    self.assertEqual(spec.position, WINDOW - 1 + m)
                self.assertEqual(spec.pos, spec.pos_buf.item())
                self.assertTrue(native.call_args.args[-1])
                self.assertEqual(native.call_args.kwargs["capacity"], spec.max_seq_len)
                self.assertEqual(native.call_args.args[3].data_ptr(), slots.data_ptr())
                self.assertIs(native.call_args.args[4], count)
                dst = torch.arange(WINDOW - 1, WINDOW - 1 + m)
                for t in (*spec.ring, *spec.packed[:2]):
                    stage = t.size(2) - STAGE
                    self.assertTrue(torch.equal(t[0, 0, dst % stage, 0], stage + slots[:m].long()))
                with self.assertRaises(RuntimeError):
                    spec.commit_tree_gpu(slots, count)
            spec = controller()
            # Device-only commits can alternate with graph replays without
            # consulting the Python position. Explicit host access resyncs it.
            with patch.object(torch.Tensor, "item", no_read):
                for n in (3, 0, 19):
                    spec.verify_step(*args)
                    with patch.object(torch.Tensor, "tolist", no_read):
                        spec.commit_tree_gpu(slots[:n], count.new_tensor(n))
                    self.assertTrue(spec._position_dirty)
            self.assertEqual(spec.pos, 2047 + 22)
            self.assertFalse(spec._position_dirty)
            spec.verify_step(*args)
            for s, c, h in ((slots.long(), count, None), (slots[::2], count, None),
                            (slots, count.long(), None), (slots, slots, None), (slots, count, -1),
                            (slots, count, 33), (slots[:2], count, 3), (slots, count, count)):
                with self.assertRaises(ValueError):
                    spec.commit_tree_gpu(s, c, h)
            spec._position = spec.max_seq_len
            spec.pos_buf.fill_(spec.max_seq_len)
            with self.assertRaises(ValueError):
                spec.commit_tree_gpu(slots, count, 32)
            spec.commit_tree_gpu(slots, count.new_zeros(1), 0)
            self.assertFalse(spec._pending)
        STATS["gpu_commit_controller"] = dict(backend="CPU simulation", m=list(SUPPORTED_M),
                                              wrap=True, no_commit_readback=True, mismatches=0)

    def test_dflash2_taps_and_storage(self):
        self.assertEqual(TAPS, (17, 34, 51))
        self.assertEqual(DFLASH2_TAPS, (0, 12, 24, 36, 48))
        for bad in ((), [1, 2], None, (-1,), (52,), (1, 1), (True,), (1.,), ("0",)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                MuseGlimmer262KSpecEngine(None, taps=bad)
        for bad in (0, LAYERS + 1):
            with self.assertRaises(ValueError):
                storage(128, num_taps=bad)
        for m in SUPPORTED_M:
            default = storage(262144, m)
            self.assertEqual(storage(262144, m, num_taps=3), default)
            five = storage(262144, m, num_taps=5)
            self.assertEqual(default["kv_bytes"], five["kv_bytes"])
            for key in ("scratch_bytes", "persistent_bytes"):
                self.assertEqual(five[key] - default[key], 2 * 2 * native_rows(m) * DIM)
        self.assertEqual(storage(262144)["scratch_bytes"], 74640068 - 32 * 4096 * 2)
        self.assertEqual(storage(262144, rows=16)["scratch_bytes"], 37320036 - 16 * 4096 * 2)
        STATS["dflash2_scratch_bytes"] = storage(262144, num_taps=5)["scratch_bytes"]

    def test_ids_only_and_trusted_commit(self):
        spec = controller(taps=DFLASH2_TAPS, save_logits=False)
        with patch.object(cuda, "kv_commit_262k_b1") as copy, patch.object(
                spec, "_check_commit", side_effect=AssertionError("unnecessary path walk")):
            for m in SUPPORTED_M:
                ids, hidden = spec.verify_step(*runner.inputs(range(m), range(-1, m-1), "cpu"))
                self.assertEqual(hidden.shape, (m, 5, DIM))
                self.assertEqual(ids.tolist(), list(range(m)))
                self.assertEqual(spec.logits.numel(), 0)
                spec.commit_linear(1, check=False)
                self.assertEqual(tuple(copy.call_args.args[-1]), (0,))
            tree = runner.inputs(range(4), [2, -1, 1, 2], "cpu")
            spec.verify_step(*tree)
            slots = [1, 2, 0]
            spec.commit_tree(slots, check=False)
            self.assertIs(copy.call_args.args[-1], slots)
            self.assertEqual(spec.pos, 2047 + STAGE + len(slots))
            self.assertEqual(spec.pos_buf.item(), spec.pos)
            spec.verify_step(*tree)
            with self.assertRaises(ValueError):
                spec.commit_linear(5, check=False)
            spec.max_seq_len = spec.pos
            with self.assertRaises(ValueError):
                spec.commit_tree(slots, check=False)
            spec.commit_linear(0, check=False)

    def test_prefill_with_taps(self):
        # Use a generator for the longest case and watch how far it is read
        # before the first layer runs. Never materialize the full prompt.
        for n, k, chunk_size, streamed in ((1, 2048, 1, False), (5, 8, 2, True),
                                           (13, 7, 4, False), (10, 1, 3, True),
                                           (16, 8, 4, False), (524288, 2048, 1023, True)):
            with self.subTest(n=n, k=k):
                spec = controller(taps=DFLASH2_TAPS, save_logits=False)
                spec.max_seq_len = 524288
                raw = torch.arange(20).float()[None, None]
                spec.engine = SimpleNamespace(norm_weight=None, lm_head=SimpleNamespace(forward=lambda _: raw),
                                              output_multiplier=1., softcap=20.)
                spec._kv = ()
                progress, overlap = [], []
                read = 0

                def ids():
                    nonlocal read
                    for i in range(n):
                        read += 1
                        yield i % VOCAB

                def chunk(model, banks, tokens, start, taps, *, tap_slice):
                    end = start + tokens.size(1)
                    self.assertLessEqual(read - start, k + chunk_size)
                    self.assertEqual(tokens[0, 0].item(), start % VOCAB)
                    self.assertLessEqual(tokens.size(1), chunk_size)
                    first = max(0, n-k, start)
                    if first >= end:
                        self.assertEqual(taps, {})
                        self.assertIsNone(tap_slice)
                    else:
                        self.assertEqual(tap_slice, slice(first-start, end-start))
                        self.assertEqual(tuple(taps), DFLASH2_TAPS)
                        overlap.extend(range(first, end))
                        for layer, dst in taps.items():
                            self.assertEqual(dst.stride(), (5*DIM, 1))
                            dst.copy_(((torch.arange(first, end) % 127) + layer)[:, None])
                    return torch.ones(1, 1, DIM)

                with patch("torch.cuda.device", return_value=nullcontext()), \
                        patch.object(engine, "run_chunk", side_effect=chunk):
                    seed, tail, start = spec.prefill_with_taps(
                        ids() if streamed else range(n), k, chunk_size,
                        progress=lambda end, total: progress.append((end, total)))
                self.assertEqual((seed, start, spec.pos, spec.pos_buf.item()), (19, max(0, n-k), n, n))
                self.assertEqual(overlap, list(range(start, n)))
                self.assertEqual(tail.shape, (min(k, n), 5, DIM))
                self.assertEqual(tail.dtype, torch.bfloat16)
                self.assertEqual(tail.untyped_storage().nbytes(), min(k, n)*5*DIM*2)
                self.assertEqual(spec.logits.numel(), 0)
                expected = torch.arange(start, n)[:, None] % 127 + torch.tensor(DFLASH2_TAPS)
                self.assertTrue(torch.equal(tail[:, :, -1], expected.bfloat16()))
                self.assertTrue(torch.equal(spec._hidden[0], tail[-1]))
                spec._hidden.zero_()
                self.assertTrue(torch.equal(tail[:, :, 0], expected.bfloat16()))
                self.assertEqual(progress[-1], (n, n))
                if not streamed:
                    self.assertTrue(all(total == n for _, total in progress))
                if n == 524288:
                    STATS["dflash2_tail"] = dict(prompt=n, start=start, shape=list(tail.shape),
                                                bytes=tail.numel()*tail.element_size())
        for bad in (0, -1):
            with self.assertRaises(ValueError):
                spec.prefill_with_taps([1], tail_len=bad)
        for bad in ([], [-1], [VOCAB]):
            with self.assertRaises(ValueError):
                spec.prefill_with_taps(bad)

    def test_suffix_matches_full_prefill(self):
        prefix = list(range(1, 14))
        for n, tail_len, size, save in ((1, WINDOW, 1024, False), (13, 7, 4, True),
                                       (8, 1, 3, True), (6, 10, 2, False)):
            with self.subTest(n=n, tail_len=tail_len):
                suffix = torch.arange(2*n, dtype=torch.int32)[::2]
                ids = prefix + suffix.tolist()
                spec = controller(taps=DFLASH2_TAPS, save_logits=save)
                spec.max_seq_len = len(ids)
                spec.engine = SimpleNamespace(norm_weight=None, output_multiplier=1., softcap=20.,
                                              lm_head=SimpleNamespace(forward=lambda h: h[..., :20]))
                cache = torch.full((len(ids),), -1, dtype=torch.long)
                spec._kv = (cache,)
                chunks, progress = [], []

                def chunk(model, banks, tokens, start, taps, *, tap_slice):
                    self.assertIs(banks, spec._kv)
                    self.assertEqual(tokens.dtype, torch.long)
                    end = start + tokens.size(1)
                    chunks.append((start, end, tap_slice))
                    self.assertEqual(tokens[0].tolist(), ids[start:end])
                    # Stand in for a causal layer that depends on prior KV.
                    states = tokens[0].cumsum(0) + (cache[start-1] if start else 0)
                    cache[start:end].copy_(states)
                    if tap_slice is None:
                        self.assertFalse(taps)
                    else:
                        self.assertEqual(tuple(taps), spec.taps)
                        for i, dst in taps.items():
                            dst.copy_(states[tap_slice, None] + i)
                    return F.one_hot(states[-1] % 20, DIM).view(1, 1, DIM).bfloat16()

                with patch("torch.cuda.device", return_value=nullcontext()), \
                        patch.object(engine, "run_chunk", side_effect=chunk):
                    seed, full, _ = spec.prefill_with_taps(ids, tail_len=len(ids), chunk_size=7)
                    expected_cache, logits = cache.clone(), spec.logits.clone()
                    cache.fill_(-1)
                    spec.prefill_with_taps(prefix, chunk_size=5)
                    chunks.clear()
                    spec._pending, spec._pending_masks = 2, (1, 3)
                    spec._position, spec._position_dirty = 0, True  # device-only commit
                    first, tail, tap_start = spec.prefill_suffix_with_taps(
                        suffix, len(prefix), chunk_size=size, tail_len=tail_len,
                        progress=lambda done, total: progress.append((done, total)))
                k = min(n, tail_len)
                self.assertEqual((first, tap_start), (seed, len(ids)-k))
                self.assertTrue(torch.equal(cache, expected_cache))
                self.assertTrue(torch.equal(spec.logits, logits))
                self.assertEqual(tail.shape, (k, len(spec.taps), DIM))
                self.assertEqual(tail.untyped_storage().nbytes(), k*len(spec.taps)*DIM*2)
                self.assertTrue(torch.equal(tail, full[-k:]))
                self.assertTrue(torch.equal(spec._hidden[0], tail[-1]))
                spec._hidden.zero_()
                self.assertTrue(torch.equal(tail, full[-k:]))
                expected_chunks = []
                for lo in range(len(prefix), len(ids), size):
                    hi = min(lo+size, len(ids))
                    capture = slice(max(0, tap_start-lo), hi-lo) if hi > tap_start else None
                    expected_chunks.append((lo, hi, capture))
                self.assertEqual(chunks, expected_chunks)
                self.assertEqual(progress, [(end-len(prefix), n) for _, end, _ in chunks])
                self.assertFalse(spec._position_dirty)
                self.assertEqual((spec.position, spec.pos_buf.item()), (len(ids), len(ids)))
                self.assertEqual((spec._pending, spec._pending_masks), (0, None))

    def test_restore_position_and_suffix_guards(self):
        spec = controller()
        spec._pending, spec._pending_masks = 2, (1, 3)
        spec._position_dirty = True
        before = [t.clone() for t in (*spec.ring, *spec.packed)]
        for bad in (-1, spec.max_seq_len + 1, 3.5):
            with self.assertRaises((TypeError, ValueError)):
                spec.restore_position(bad)
        self.assertEqual((spec.pos_buf.item(), spec._pending, spec._pending_masks), (2047, 2, (1, 3)))
        for p in (0, spec.max_seq_len, 2198):
            spec.restore_position(p)
            self.assertFalse(spec._position_dirty)
            self.assertEqual((spec.pos, spec.pos_buf.item()), (p, p))
            self.assertEqual((spec._pending, spec._pending_masks), (0, None))
        for ids, start, kwargs in (([1], 2197, {}), ([], 2198, {}), ([1, 2, 3], 2198, {}),
                                   ([-1], 2198, {}), ([VOCAB], 2198, {}),
                                   ([1], 2198, dict(tail_len=0)), ([1], 2198, dict(chunk_size=0)),
                                   ([1], 2198, dict(chunk_size=1025))):
            with self.assertRaises(ValueError):
                spec.prefill_suffix_with_taps(ids, start, **kwargs)
            self.assertEqual(spec.position, 2198)
        for old, cur in zip(before, (*spec.ring, *spec.packed), strict=True):
            self.assertTrue(torch.equal(old, cur))
        spec._clear()
        with self.assertRaises(ValueError):
            spec.prefill_suffix_with_taps([1], 0)

    def test_suffix_cancellation(self):
        spec = controller()
        spec.engine, spec._kv = Mock(), ()
        spec.max_seq_len = 262144
        spec.restore_position(260000)
        progress = Mock(side_effect=RuntimeError("cancelled"))
        with patch("torch.cuda.device", return_value=nullcontext()), patch.object(engine, "run_chunk") as run:
            with self.assertRaisesRegex(RuntimeError, "cancelled"):
                spec.prefill_suffix_with_taps(range(1025), 260000, progress=progress)
        progress.assert_called_once_with(1024, 1025)
        run.assert_called_once()
        self.assertEqual(run.call_args.args[3], 260000)
        spec.engine.lm_head.forward.assert_not_called()
        self.assertIsNone(spec.position)
        with self.assertRaises(ValueError):
            spec.prefill_suffix_with_taps([1], 260000)

    def test_legacy_prefill_and_tensor_tail(self):
        spec = controller()
        raw = torch.arange(20).float()[None, None]
        spec.engine = SimpleNamespace(norm_weight=None, lm_head=SimpleNamespace(forward=lambda _: raw),
                                      output_multiplier=1., softcap=20.)
        spec._kv = ()
        chunks = []

        def chunk(model, banks, tokens, start, taps, *, tap_slice):
            self.assertEqual(tokens.dtype, torch.int64)
            chunks.append(tokens.flatten().tolist())
            for layer, dst in taps.items():
                if tap_slice is None:
                    self.assertEqual(dst.shape, (DIM,))
                    dst.fill_(layer + tokens[0, -1].item())
                else:
                    dst.copy_(tokens[0, tap_slice, None] + layer)
            return torch.ones(1, 1, DIM)

        with patch("torch.cuda.device", return_value=nullcontext()), \
                patch.object(engine, "run_chunk", side_effect=chunk):
            seed, last = spec.prefill_chunked(iter(range(7)), 3)
            self.assertEqual((seed, chunks), (19, [[0, 1, 2], [3, 4, 5], [6]]))
            self.assertEqual(last[:, 0].tolist(), [i+6 for i in TAPS])
            self.assertTrue(torch.equal(spec.logits, (torch.tanh(raw*(1./20))*20).view(1, -1)))
            chunks.clear()
            seed, tail, start = spec.prefill_with_taps(torch.arange(14, dtype=torch.int32)[::2], 4, 3)
            self.assertEqual((seed, chunks, start), (19, [[0, 2, 4], [6, 8, 10], [12]], 3))
            self.assertEqual(tail[:, 0, 0].tolist(), [i+17 for i in (6, 8, 10, 12)])
            for dtype in (torch.uint16, torch.uint32, torch.uint64):
                seed, last = spec.prefill(torch.tensor([12, 17], dtype=dtype))
                self.assertEqual(last[:, 0].tolist(), [i+17 for i in TAPS])
            for bad in (torch.tensor([VOCAB]), torch.zeros(2, 1), torch.ones(4),
                        torch.tensor([2**32-1], dtype=torch.uint32), torch.tensor([VOCAB], dtype=torch.uint64)):
                with self.assertRaises(ValueError):
                    spec.prefill_with_taps(bad)

    def test_commit_guards(self):
        spec = controller()
        tree = runner.inputs([5, 6, 7, 8], [-1, 0, 0, 2], "cpu")
        ids, taps = spec.verify_step(*tree)
        self.assertEqual((ids.shape, taps.shape, spec.pos), ((4,), (4, 3, DIM), 2047))
        self.assertIs(spec.logits, spec.logits_buf)
        for invalid in ([1], [0, 1, 3], [0, 0], [4], [-1]):
            with self.assertRaises(ValueError):
                spec.commit_tree(invalid)
        with patch.object(cuda, "kv_commit_262k_b1") as copy:
            spec.commit_262k([0, 2, 3])
            self.assertEqual(copy.call_args.args[-1], [0, 2, 3])
            self.assertEqual((spec.pos, spec.pos_buf.item()), (2050, 2050))
            with self.assertRaises(RuntimeError):
                spec.commit_tree([])
            spec.verify_step(*tree)
            spec.commit_linear(0)
            self.assertEqual(copy.call_count, 1)
            spec.verify_step(*tree)
            spec.commit_linear(2)
            self.assertEqual(copy.call_args.args[-1], [0, 1])
            self.assertEqual((spec.pos, spec.pos_buf.item()), (2052, 2052))
            self.assertEqual(spec.step_m1(11), 0)
            self.assertEqual(spec.pos, 2053)

    def test_full_capacity_staging_and_replacement(self):
        spec = controller(2199)
        tree = runner.inputs(range(STAGE), range(-1, STAGE-1), "cpu")
        spec.verify_step(*tree)
        with self.assertRaises(ValueError):
            spec.commit_linear(2)
        one = runner.inputs([11], [-1], "cpu")
        spec.verify_step(*one)
        with patch.object(cuda, "kv_commit_262k_b1") as copy:
            spec.commit_linear(1)
            spec.verify_step(*tree)
            self.assertEqual(spec.position, spec.max_seq_len)
            with self.assertRaises(ValueError):
                spec.commit_tree([0])
            spec.commit_tree([])
            self.assertEqual(copy.call_count, 1)
        for bad in ((tree[0].int(), *tree[1:]), (tree[0], tree[1][:-1], tree[2]),
                    (torch.tensor([VOCAB]), *one[1:]), (one[0], one[1] * 0, one[2])):
            with self.assertRaises(ValueError):
                spec.verify_step(*bad)
        spec._position = None
        with self.assertRaises(RuntimeError):
            spec.verify_step(*one)

    def test_all_row_counts(self):
        spec = controller()
        for m in SUPPORTED_M:
            args = runner.inputs(range(m), range(-1, m-1), "cpu")
            ids, h = spec.verify_step(*args)
            spec.graphs[m].replay.assert_called_once_with()
            self.assertEqual((len(ids), len(h), len(spec.logits)), (m, m, m))
            n = native_rows(m)
            self.assertEqual(spec._mask[:m].view(torch.uint32).tolist(), linear_layout(m)[0])
            self.assertEqual(spec._mask[m:n].view(torch.uint32).tolist(), [1 << i for i in range(m, n)])
            if n != m:
                with self.assertRaises(ValueError):
                    spec.commit_tree([m])
            spec.commit_linear(0)

    def test_allocation_and_schedule(self):
        # Meta tensors preserve sizes, views and strides without allocating large KV.
        proj = SimpleNamespace(q_lin=None, scale=None, offset=None)
        ref = SimpleNamespace(emb_packed=SimpleNamespace(device=SimpleNamespace(type="cuda")),
                              emb_scale=None, emb_offset=None, norm_weight=None, lm_head=proj)
        ref.layers = [SimpleNamespace(
            is_global=(i+1) % 4 == 0, k_cache=None, v_cache=None, input_layernorm=None,
            pre_feedforward_layernorm=None, post_attention_layernorm=None,
            post_feedforward_layernorm=None, qkvg_proj=proj, o_proj=proj,
            gate_up_proj=proj, down_proj=proj) for i in range(LAYERS)]
        ref._make_rope = lambda x: (x, x)
        empty = torch.empty

        def meta_storage(shape, device, dtype):
            return empty(shape, dtype=dtype, device="meta")

        for cap, size in ((262144, 16), (262144, 24), (262144, 32), (524288, 32)):
            with patch.multiple(torch, empty=meta_storage, zeros=meta_storage):
                spec = MuseGlimmer262KSpecEngine(ref, cap, supported_m=tuple(range(1, size + 1)))
            self.assertEqual((spec.temperature, spec.top_p, spec.top_k, spec.seed), (0., 1., 0, 0))
            self.assertEqual((spec._sample_state.shape, spec._sample_state.dtype), ((8,), torch.int32))
            self.assertEqual(spec.kv_bytes, storage(cap)["kv_bytes"])
            self.assertEqual(spec.scratch_bytes, storage(cap, rows=size)["scratch_bytes"])
            self.assertEqual((spec.bf16_window, spec.q4_cap), (0, cap))
            self.assertEqual(spec._kv[3][0].shape, (2, STAGE, 128))
            self.assertEqual(spec._kv[3][2].shape, (2, cap + STAGE, 64))
            self.assertEqual(spec._kv[3][3].shape, (2, cap + STAGE, 8))
            self.assertEqual(spec._kv[0][0].shape, (2, WINDOW + STAGE, 128))
            self.assertIsNone(ref.layers[0].k_cache)
        for m in NATIVE_M:
            with patch.object(engine, "cuda") as ext:
                spec._launch(m)
                self.assertEqual(ext.softcap_argmax_m_b1.call_args.args[1].shape, (m, VOCAB))
                state, pos, prefill_flag = ext.softcap_argmax_m_b1.call_args.args[3:]
                self.assertIs(state, spec._sample_state)
                self.assertIs(pos, spec.pos_buf)
                self.assertIs(prefill_flag, False)
                self.assertEqual(ext.w4a8_dp4a_gemm_m_b1.call_count, 209)
                self.assertEqual(ext.qkv_cache_262k_m_b1.call_count, 52)
                self.assertEqual(ext.attention_swa_ring_tree_m_b1.call_count, 39)
                self.assertEqual(ext.attention_global_q4_tree_m_b1.call_count, 13)
                self.assertTrue(all(call.args[3] is None for call in ext.qkv_cache_262k_m_b1.call_args_list))
                for fn in (ext.attention_swa_ring_tree_m_b1, ext.attention_global_q4_tree_m_b1):
                    for call in fn.call_args_list:
                        gate = call.args[1]
                        self.assertEqual((gate.shape, gate.stride(), gate.storage_offset()),
                                         ((m, 32, 128), (8704, 128, 1), 4608))
                        self.assertIs(gate._base, spec._work)
                        self.assertIsNone(call.args[-1])
                self.assertGreaterEqual(spec._arena.numel(), m * DIM * (1 + FFN // 512))
                for call in ext.w4a8_dp4a_gemm_m_b1.call_args_list:
                    self.assertIs(call.kwargs.get("workspace"), spec._arena if call.args[0].size(1) == FFN else None)
                for i, call in enumerate(ext.residual_norm_quant_m_b1.call_args_list[1::2]):
                    tap = call.args[-1]
                    if i in TAPS:
                        self.assertEqual((tap.shape, tap.stride()), ((m, DIM), (3 * DIM, 1)))
                    else:
                        self.assertIsNone(tap)
                calls = ext.w4a8_dp4a_gemm_m_b1.call_args_list
                for call, k, n in zip(calls[:4]+calls[-1:], (DIM, 4096, DIM, FFN, DIM),
                                      (8704, DIM, 2*FFN, DIM, VOCAB)):
                    codes, scale, ag, *_, y = call.args
                    self.assertEqual((codes.shape, scale.shape, ag.shape, y.shape),
                                     ((m, k), (m,), (m, k//256), (m, n)))
        # Use synthetic times to check the measurement scope and units.
        with patch.object(runner, "time_calls", side_effect=[1., 2., 3., 4., 5., 6., 7.]) as measure:
            times = runner.kernel_breakdown(spec, 12, None)
        groups = [call.args[1] for call in measure.call_args_list]
        self.assertEqual(list(map(len, groups)), [52, 52, 52, 52, 1, 13, 39])
        self.assertEqual([len({id(c[2]) for c in group}) for group in groups[-2:]], [13, 39])
        self.assertEqual((times["gemm_52_ms"], times["gemm_total_ms"], times["global_q4_13_ms"],
                          times["swa_39_ms"]), (10., 15., 6., 7.))
        self.assertEqual(times["per_projection_us"]["dn"], 4000/52)
        self.assertEqual(times["per_projection_us"]["lm"], 5000.)
        for taps in (DFLASH2_TAPS, (51, 0, 34, 12), (0,), tuple(range(LAYERS))):
            with patch.multiple(torch, empty=meta_storage, zeros=meta_storage):
                spec = MuseGlimmer262KSpecEngine(ref, cap, taps=taps, save_logits=False)
            self.assertEqual(spec.scratch_bytes, storage(cap, num_taps=len(taps))["scratch_bytes"])
            self.assertEqual(spec._hidden.shape, (STAGE, len(taps), DIM))
            self.assertEqual(spec._tap_index, {layer: k for k, layer in enumerate(taps)})
            with patch.object(engine, "cuda") as ext:
                spec._launch(STAGE)
                self.assertIsNone(ext.softcap_argmax_m_b1.call_args.args[1])
                for i, call in enumerate(ext.residual_norm_quant_m_b1.call_args_list[1::2]):
                    tap = call.args[-1]
                    if i in taps:
                        self.assertEqual(tap.stride(), (len(taps)*DIM, 1))
                        self.assertEqual(tap.storage_offset(), taps.index(i)*DIM)
                    else:
                        self.assertIsNone(tap)

    def test_capture_restores_pending(self):
        for window in (0, 8192):
            with self.subTest(window=window):
                self.check_capture_restores_pending(window)

    def check_capture_restores_pending(self, window):
        spec = controller()
        spec.bf16_window = min(window, spec.max_seq_len)
        spec.packed = tuple(t.fill_(11)[None] for t in cpu_global(spec.max_seq_len, window))
        spec.verify_step(*runner.inputs([5, 6, 7, 8], [-1, 0, 0, 2], "cpu"))
        spec.graphs = {}
        spec._capture_stream = Mock()
        state = [*spec.ring, *spec.packed, spec._tokens, spec.pos_buf,
                 spec._mask, spec._depth, spec._ids, spec._hidden, spec.logits_buf]
        saved = [t.clone() for t in state]

        def warmup(m):
            staged = spec.packed if window == 0 else spec.packed[:2]
            for t in (*spec.ring, *staged):
                t[:, :, -STAGE:].fill_(27)
            spec.logits.fill_(99)
            spec._hidden.fill_(88)
            spec._ids.fill_(77)

        spec._launch = Mock(side_effect=warmup)
        with patch("torch.cuda.device", side_effect=lambda *_: nullcontext()), \
                patch("torch.cuda.stream", side_effect=lambda *_: nullcontext()), \
                patch("torch.cuda.current_stream", return_value=Mock()), \
                patch("torch.cuda.CUDAGraph", side_effect=Mock), \
                patch("torch.cuda.graph", side_effect=lambda *a, **kw: nullcontext()):
            spec.capture_graphs((3, 4, 6, 17, 24, 31, 32), positions=(0, 128, 2200))
            runs = spec._launch.call_count
            spec.capture_graphs((3, 4, 6, 17, 24, 31, 32), positions=(13, 192, 2091))
            self.assertEqual(spec._launch.call_count, runs)
        self.assertIs(spec.graphs[3], spec.graphs[4])
        self.assertIs(spec.graphs[17], spec.graphs[24])
        self.assertIs(spec.graphs[31], spec.graphs[32])
        self.assertEqual(len(spec._native_graphs), 4)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(state, saved)))
        self.assertEqual(spec._pending, 4)

    def test_graph_warp_selector(self):
        spec = controller()
        spec._native_graphs = {m: spec.graphs[m] for m in NATIVE_M}
        small = spec.graphs[6]
        self.addCleanup(cuda.set_imma_small_n_warps, spec._imma_warps)
        self.addCleanup(cuda.set_imma_v6_config, *spec._imma_config)
        self.addCleanup(cuda.set_imma_down_warps, spec._down_warps)
        for warps, down, cfg in [(w, 0, spec._imma_config) for w in (1, 2, 4)] + [
                (4, 2, (True, 4, 1)), (4, 2, (False, 4, 1)), (4, 2, (False, 8, 1)), (4, 2, (False, 8, 2))]:
            cuda.set_imma_small_n_warps(warps)
            cuda.set_imma_down_warps(down)
            cuda.set_imma_v6_config(*cfg)
            fresh = Mock()
            def recapture(sizes):
                self.assertEqual(sizes, (7,))
                self.assertEqual(set(spec._native_graphs), {1, 2, 4, 6})
                self.assertEqual(set(spec.graphs), set(range(1, 7)))
                spec.graphs[7] = spec._native_graphs[8] = fresh
            with patch.object(spec, "capture_graphs", side_effect=recapture) as capture:
                self.assertIs(spec._graph(7), fresh)
                self.assertIs(spec._graph(7), fresh)
                capture.assert_called_once()
                self.assertIs(spec._graph(6), small)


def cpu_global(capacity, window):
    return tuple(torch.empty(shape[1:], dtype=dtype) for shape, dtype in cache_layout(capacity, window)[1])


@contextmanager
def host_dll(cpp):
    """Compile x64 CPU functions without linking CUDA."""
    from _ctypes import FreeLibrary
    from fast_muse_262k.build_ext import MSVC, KIT, SDK, CUDA

    cc = MSVC / "bin/Hostx64/x64"
    inc = [MSVC / "include", KIT / "Include" / SDK / "ucrt", CUDA / "include"]
    libs = [MSVC / "lib/x64", *(KIT / "Lib" / SDK / d / "x64" for d in ("ucrt", "um"))]
    env = dict(os.environ, INCLUDE=os.pathsep.join(map(str, inc)), LIB=os.pathsep.join(map(str, libs)))
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        (Path(tmp) / "probe.cpp").write_text(re.sub(r"#pragma unroll(?: \d+)?", "", cpp), encoding="utf-8")
        subprocess.run([cc / "cl.exe", "/nologo", "/O2", "/LD", "/MD", "/EHsc", "/std:c++17",
                        "/utf-8", "/fp:precise", "/WX", "probe.cpp"], env=env, cwd=tmp, check=True)
        dll = ctypes.CDLL(str(Path(tmp) / "probe.dll"))
        try:
            yield dll
        finally:
            FreeLibrary(dll._handle)


@contextmanager
def host_global_kv():
    """Compile the actual QKV and commit bodies as x64 CPU functions."""
    src = (HERE / "muse_262k_cuda.cu").read_text()

    def section(begin, end):
        start = src.index(begin)
        return src[start:src.index(end, start)]

    # Replay a warp to resolve one additional shuffle per pass. K has five
    # RMS shuffles and six for min/max. The twelfth pass sees all results.
    cpp = r"""
#include <cstdint>
#include <cmath>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
struct Index { int x, y; } blockIdx, threadIdx;
int site;
float __shfl_xor_sync(unsigned, float x, int delta) {
    static float slots[16][32];
    float* row = slots[site++];
    int lane = threadIdx.x & 31;
    row[lane] = x;
    return row[lane ^ delta];
}
float __fdiv_rn(float a, float b) { return a/b; }
float __fmul_rn(float a, float b) { return a*b; }
float __fadd_rn(float a, float b) { return a+b; }
float rsqrtf(float a) { return float(1.0/std::sqrt(double(a))); }
"""
    cpp += section("using bf =", "struct Path {")
    cpp += section("constexpr unsigned FULL", "template<int Threads, bool Max>")
    cpp += section("struct Encoded4 {", "\nvoid qkv(cudaStream_t s,")
    cpp += section("__device__ __forceinline__ void confirm_global", "__global__ void prefill_write")
    cpp += section("__device__ __forceinline__ void copy_slot", "__global__ void kv_commit_262k_b1_kernel")
    cpp += r"""
extern "C" __declspec(dllexport) void run(void** t, int w, int pitch, int n,
                                         const bf* raw, int p, const int* path) {
    Cache kv{(bf*)t[0], (bf*)t[1], (uint4*)t[2], (uint4*)t[3], (uint4*)t[4], (uint4*)t[5],
             w + pitch - (w ? 0 : STAGE), w, pitch, nullptr, nullptr};
    if (raw) {
        blockIdx.x = 8;  // K0, K1, V0, V1
        for (blockIdx.y = 0; blockIdx.y < n; ++blockIdx.y)
            for (int warp = 0; warp < 4; ++warp)
                for (int pass = 0; pass < 12; ++pass)
                    for (int lane = 0; lane < 32; ++lane) {
                        site = 0;
                        threadIdx.x = warp*32 + lane;
                        qkv_cache_262k_m_b1_kernel<true>(raw, nullptr, nullptr, kv, nullptr, nullptr);
                    }
    } else {
        for (blockIdx.x = 39*2; blockIdx.x < LAYERS*2; ++blockIdx.x)
            for (blockIdx.y = 0; blockIdx.y < 2; ++blockIdx.y)
                for (int dst = 0; dst < n; ++dst)
                    for (int pass = 0; pass < (w ? 7 : 1); ++pass)
                        for (int lane = 0; lane < 32; ++lane) {
                            site = 0;
                            threadIdx.x = dst*32 + lane;
                            copy_slot(kv, p, dst, path[dst]);
                        }
    }
}
"""
    def args(bank):
        pointers = (ctypes.c_void_p * 6)(*(t.data_ptr() for t in bank))
        return pointers, bank[0].size(-2) - STAGE, bank[2].size(-2)

    def stage(bank, raw):
        for i, layer in enumerate(raw):
            dll.run(*args([t[i] for t in bank]), len(layer), ctypes.c_void_p(layer.data_ptr()), 0, None)

    def commit(bank, p, slots):
        path = (ctypes.c_int * len(slots))(*slots.tolist())
        dll.run(*args(bank), len(slots), None, p, path)

    with host_dll(cpp) as dll:
        dll.run.restype = None
        yield stage, commit


def host_v6():
    """Replay the CUDA row bodies on x64. Each sweep resolves another
    shuffle/shared dependency. This checks arithmetic and indexing, not
    scheduling or device approximations of rsqrt, exp and div.full.
    """
    src = (HERE / "muse_262k_cuda.cu").read_text()

    def section(begin, end):
        i = src.index(begin)
        return src[i:src.index(end, i)]

    cpp = r"""
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using std::min;
using std::max;
#define CUDART_INF_F INFINITY
#define EXPORT extern "C" __declspec(dllexport)
struct Index { int x, y; } blockIdx, threadIdx, blockDim;
int site, group;
float* totals;
float* inputs;
float* fp_output;
void __syncthreads() {}
float __shfl_sync(unsigned, float x, int src) {
    static float slots[288][1024];
    float* row = slots[site++] + (threadIdx.x & ~31);
    row[threadIdx.x & 31] = x;
    return row[src];
}
float __shfl_xor_sync(unsigned mask, float x, int delta) {
    return __shfl_sync(mask, x, (threadIdx.x & 31) ^ delta);
}
int __reduce_add_sync(unsigned, int x) {
    static int slots[4][1024];
    int* row = slots[group++] + (threadIdx.x & ~31);
    row[threadIdx.x & 31] = x;
    int sum = 0;
    for (int i = 0; i < 32; ++i) sum += row[i];
    return sum;
}
float __fdiv_rn(float a, float b) { return a/b; }
float __fadd_rn(float a, float b) { return a+b; }
int __float2int_rn(float a) { return int(nearbyintf(a)); }
float rsqrtf(float a) { return float(1.0/std::sqrt(double(a))); }
"""
    cpp += section("using bf =", "void embed(cudaStream_t,")
    cpp += section("template<int K>\n__device__ __forceinline__ Quant row_at",
                   "template<int M>\n__global__ __launch_bounds__(1024) void swiglu")
    cpp += section("constexpr int SWA_SPLITS", "static_assert(GTILE")
    cpp += section("__device__ __forceinline__ B4 merge_head", "cudaError_t attend(cudaStream_t s,")
    cpp += "float __fmul_rn(float a, float b) { return a*b; }\n"
    cpp += section("struct Encoded4 {", "\nvoid qkv(cudaStream_t s,")
    # Separate shared arrays for the two RMS calls during sequential replay.
    cpp = cpp.replace("__shared__", "static").replace("__launch_bounds__(1024)", "")
    cpp = cpp.replace("__device__ __forceinline__ float inv_rms(", "template<int Site=0> float inv_rms(")
    cpp = cpp.replace("float inv = inv_rms(row, 1e-5f);", "float inv = inv_rms<1>(row, 1e-5f);", 1)
    cpp = cpp.replace("float mean = __fdiv_rn(total,", "totals[Site*NORM_THREADS+t] = total;\n"
                      "    float mean = __fdiv_rn(total,")
    cpp = re.sub(r'asm\("div\.full\.f32 .+?\);', 'inv = 1.f / __half2float(s);', cpp)
    cpp = cpp.replace("unsigned packed = 0;", "memcpy(inputs + idx*4, v[j], 4*sizeof(float));\n"
                      "            unsigned packed = 0;")
    cpp += r"""
Quant output(void** t) { return {(int8_t*)t[0], (fp16*)t[1], (int*)t[2]}; }
EXPORT void copy_gate(const bf* raw, bf* gate, int pitch) {
    for (blockIdx.y=0; blockIdx.y<STAGE; ++blockIdx.y)
        for (blockIdx.x=9; blockIdx.x<17; ++blockIdx.x)
            for (threadIdx.x=0; threadIdx.x<128; ++threadIdx.x)
                qkv_cache_262k_m_b1_kernel<false>(raw, nullptr, nullptr, Cache{}, nullptr, gate, pitch);
}
EXPORT void norms(void** t, bool embedding) {
    inputs = (float*)t[3];
    totals = (float*)t[4];
    int64_t token = 0;
    blockIdx.x = 0;
    for (int pass = 0; pass < 40; ++pass) {
        memcpy(t[5], t[6], D*sizeof(bf));
        for (threadIdx.x = 0; threadIdx.x < NORM_THREADS; ++threadIdx.x) {
            site = group = 0;
            if (embedding)
                embedding_kernel<1>(&token, {(uint8_t*)t[11], (fp16*)t[12], (fp16*)t[13]},
                                    (float*)t[9], (bf*)t[5], output(t));
            else
                residual_kernel<1,true>((bf*)t[5], (bf*)t[7], (float*)t[8], (float*)t[9],
                                         output(t), (bf*)t[10], D);
        }
    }
}
EXPORT void attention(void** t, int row, int pitch, int stride, int last, bool save) {
    inputs = (float*)t[3];
    blockIdx.x = row;
    int depth[STAGE] = {};
    depth[row] = min(row, last);
    int pos = last - depth[row];
    Attention att{};
    att.path.pos = &pos;
    att.path.depth = depth;
    att.og = (bf*)t[4];
    att.out = output(t);
    for (int pass = 0; pass < 22; ++pass)
        for (threadIdx.x = 0; threadIdx.x < 1024; ++threadIdx.x) {
            site = group = 0;
            if (save) merge_gated_quant_kernel<true>((float*)t[5], stride, att, pitch, (bf*)t[6]);
            else merge_gated_quant_kernel<false>((float*)t[5], stride, att, pitch, nullptr);
        }
    // Independent v5.1 reference. Keep one accumulator per old warp and
    // materialize BF16 before the separate sigmoid multiply.
    int nt = min(stride, (last + 32)/32);
    for (int h = 0; h < 32; ++h) {
        const float* p = (float*)t[5] + (row*32 + h)*stride*PART;
        float high = -INFINITY;
        for (int j=0; j<nt; ++j) high = fmaxf(high, p[j*PART]);
        float mass[4] = {}, a[4][HEAD] = {};
        for (int w=0; w<4; ++w)
            for (int j=w; j<nt; j+=4) {
                const float* s = p + j*PART;
                if (s[0] == -INFINITY) continue;
                float weight = expf(s[0] - high);
                mass[w] = fmaf(weight, s[1], mass[w]);
                for (int k=0; k<HEAD; ++k) a[w][k] = fmaf(weight, s[4+k], a[w][k]);
            }
        float inv = 1.f/((mass[0]+mass[2]) + (mass[1]+mass[3]));
        for (int k=0; k<HEAD; ++k) {
            int i=h*HEAD+k;
            float y=(a[0][k]+a[2][k])+(a[1][k]+a[3][k]);
            bf rounded = __float2bfloat16_rn(y*inv);
            ((bf*)t[7])[i] = rounded;
            ((float*)t[8])[i] = rb(float(rounded)*sigmoid(float(((bf*)t[9])[i])));
        }
    }
}
"""
    cpp += section("__device__ __forceinline__ float corrected", "template<int K, int M, int Warps, bool Prefetch")
    cpp = cpp.replace("__launch_bounds__(256)", "").replace(
        "float sc = float(a_sc[m]);", "fp_output[m*D+col] = a.x; fp_output[m*D+col+1] = a.y;\n"
        "    float sc = float(a_sc[m]);")
    cpp = cpp.replace("struct WeightGroup", "uint4 stream_load(const uint4* p) { return *p; }\nstruct WeightGroup")
    cpp += r"""
template<bool Prefetch>
void weight_order(const uint4* q4, uint4* out, int n, int G, int splits) {
    int Groups = G/splits, row = 0;
    for (int r = 0; r < n; ++r) for (int c = 0; c < 4; ++c)
    for (int begin = 0; begin < G; begin += Groups) {
"""
    cpp += section("[[maybe_unused]] WeightGroup pending;", "int j = (row + 2*c)*G + g;")
    cpp += r"""
            out[(r*G+g)*8+c] = w.lo;
            out[(r*G+g)*8+c+4] = w.hi;
        }
    }
}
EXPORT void weights(const uint4* src, uint4* dst, int n, int G, int splits, bool prefetch) {
    if (prefetch) weight_order<true>(src, dst, n, G, splits);
    else weight_order<false>(src, dst, n, G, splits);
}
template<int M>
void split(void** t, int n) {
    const int G = FF/256;
    auto dots = (int*)t[0], sums = (int*)t[1];
    auto sc = (fp16*)t[2], off = (fp16*)t[3];
    auto work = (float*)t[5];
    fp_output = (float*)t[6];
    for (int m=0; m<M; ++m) for (int col=0; col<n; col+=2) {
        float acc[2] = {};
        for (int g=0; g<G; ++g) {
            float operand[2];
            for (int c=0; c<2; ++c) {
                int index = (col+c)*G+g, sum = sums[m*G+g];
                operand[c] = corrected(dots[(g*M+m)*n+col+c]-8*sum, sum, float(off[index]));
                if (g<DOWN_HALF) acc[c] = fmaf(float(sc[index]), operand[c], acc[c]);
            }
            if (g>=DOWN_HALF)
                save_pair<M>(work, g-DOWN_HALF+1, col&~7, m, (col&7)/2, operand[0], operand[1]);
        }
        save_pair<M>(work, 0, col&~7, m, (col&7)/2, acc[0], acc[1]);
    }
    blockIdx.x = 0;
    blockDim.x = 256;
    for (threadIdx.x = 0; threadIdx.x < M*n/2; ++threadIdx.x)
        finish_down_kernel<M>((float2*)work, sc, (fp16*)t[4], (bf*)t[7]);
}
EXPORT void down(void** t, int m, int n) {
    switch(m) {
        case 8: split<8>(t,n); break;
        case 12: split<12>(t,n); break;
        case 16: split<16>(t,n); break;
        case 24: split<24>(t,n); break;
        case 32: split<32>(t,n); break;
    }
}
template<int MaxStage>
void visit(int split, int warp, int p, int m, Attention att, int* hits) {
"""
    cpp += section("// For a short prefix", "stage_nodes(tile, att, p, m, split);")
    cpp += section("for (int candidate = warp; candidate < m; candidate += step)",
                   "int h = candidate * 32 + bank * 16;")
    cpp += r"""
        ++hits[candidate*SWA_SPLITS+split];
    }
}
EXPORT void schedule(int p, int m, const int* depths, int* hits) {
    Attention att{};
    att.path.depth = depths;
    for (int split=0; split<SWA_SPLITS; ++split)
        for (int warp=0; warp<(m>16 ? 16 : max(4,m)); ++warp) {
            if (m>16) visit<STAGE>(split, warp, p, m, att, hits);
            else visit<CANDIDATES>(split, warp, p, m, att, hits);
        }
}
"""
    return host_dll(cpp)


def host_ptrs(*tensors):
    assert all(t.is_contiguous() and t.device.type == "cpu" for t in tensors)
    return (ctypes.c_void_p * len(tensors))(*(t.data_ptr() for t in tensors))


class VerifierV6(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = cls.enterClassContext(host_v6())
        for name in ("norms", "attention", "weights", "down", "schedule", "copy_gate"):
            getattr(cls.lib, name).restype = None

    def setUp(self):
        self.elements = 0
        self.gen = torch.Generator().manual_seed(62089)

    def same(self, actual, expected):
        self.assertEqual((actual.dtype, actual.shape), (expected.dtype, expected.shape))
        a, b = (x.reshape(-1).contiguous().view(torch.uint8) for x in (actual, expected))
        self.assertEqual(int((a != b).sum()), 0, f"byte differences in {actual.dtype} {actual.shape}")
        self.elements += actual.numel()

    @staticmethod
    def act(m, k):
        return (torch.full((m, k), -128, dtype=torch.int8), torch.zeros(m, dtype=torch.float16),
                torch.full((m, k//256), 65537, dtype=torch.int32), torch.full((k,), torch.nan))

    def check_quant(self, out, row, expected):
        code, scale, ag, fed = out
        self.same(fed, expected)
        want_scale = (expected.abs().max() * (1./127)).clamp_min(2.**-24).half()
        want_code = (expected * want_scale.float().reciprocal()).round().clamp(-127, 127).to(torch.int8)
        self.same(scale[row], want_scale)
        self.same(code[row], want_code)
        self.same(ag[row], want_code.view(-1, 256).sum(-1, dtype=torch.int32))
        self.assertTrue((code[:row] == -128).all())

    @staticmethod
    def rms(row, eps):
        # Independent v5.1 tree. BF16 squares here are exactly representable
        # in FP32, so this ordered add has one rounding per original FMA.
        lanes = torch.zeros(128)
        for group in row.float().view(13, 128, 4):
            for values in group.unbind(1):
                lanes += values * values
        lanes = lanes.view(4, 32)
        for d in (16, 8, 4, 2, 1):
            lanes = lanes[:, :d] + lanes[:, d:]
        a, b, c, d = lanes.flatten()
        total = (a + c) + (b + d)
        inv = (total / DIM + eps).double().rsqrt().float()
        return total, row.float() * inv

    def test_residual_and_embedding(self):
        rand = lambda *s: torch.randn(s, generator=self.gen)
        for embedding in (False, True):
            for case in ("zero", "random", "tail"):
                original, y = rand(DIM).bfloat16(), rand(DIM).bfloat16()
                post, pre = rand(DIM), rand(DIM)
                if case == "random":
                    post, pre = rand(DIM+1)[1:], rand(DIM+3)[3:]
                bits = torch.randint(0, 256, (DIM//2,), dtype=torch.uint8, generator=self.gen)
                sc, off = rand(26).abs().half(), (rand(26)-8).half()
                if case == "zero":
                    original.zero_()
                    y.zero_()
                    sc.zero_()
                if case == "tail":
                    post[-1] = pre[-1] = 32
                    y[-512:] *= 32
                    sc[-2:] *= 32
                x, tap = torch.empty_like(original), torch.full_like(original, torch.nan)
                out, totals = self.act(1, DIM), torch.empty(2, 512)
                self.lib.norms(host_ptrs(*out, totals, x, original, y, post, pre, tap, bits, sc, off), embedding)
                if embedding:
                    nibbles = torch.stack((bits & 15, bits >> 4), 1).view(26, 256)
                    data = ((nibbles.float() + off.float()[:, None]) * sc.float()[:, None]).bfloat16()
                    first, v = self.rms(data.flatten(), 1e-5)
                    residual = v.bfloat16()
                else:
                    first, v = self.rms(y, 1e-8)
                    residual = original + (v * post).bfloat16()
                    self.same(tap, residual)
                self.same(x, residual)
                second, v = self.rms(residual, 1e-5)
                self.same(totals, torch.stack((first, second))[:, None].expand_as(totals))
                self.check_quant(out, 0, (v * pre).bfloat16().float())
        STATS["v6_norm"] = dict(elements=self.elements, bit_mismatches=0, threads=512, chains=128, ag=26)

    def test_merge_gated_quant(self):
        # Poison all unproduced split rows and holes with NaN. Test actual
        # head/row indexing with offsets into a non-contiguous QKVG tensor.
        raw = torch.randn(STAGE, 8704, generator=self.gen).bfloat16()
        gate = raw[:, 4608:]
        dense = gate.contiguous()
        frozen = raw.clone()
        self.assertEqual(gate.stride(), (8704, 1))
        for pitch in (4096, 8704):
            dst = torch.full((STAGE, pitch), torch.nan, dtype=raw.dtype)
            self.lib.copy_gate(ctypes.c_void_p(raw.data_ptr()), ctypes.c_void_p(dst.data_ptr()), pitch)
            self.same(dst[:, :4096], dense)
            self.assertTrue(dst[:, 4096:].isnan().all())
        cases = [(64, 0), (64, 31), (64, 32), (64, 512), (64, 543), (64, 1023),
                 (64, 1024), (64, 2046), (64, 2048), (128, 512), (128, 4094), (128, 262145)]
        for stride, last in cases:
            row = min(last, 31 if last == 543 else 2)
            n = min(stride, last // 32 + 1)
            parts = torch.full((row+1, 32, stride, 132), torch.nan)
            active = parts[row, :, :n]
            active.normal_(generator=self.gen)
            active[:, :, 1].abs_().add_(1.)
            if last == 1024:
                active[:, 4].fill_(torch.nan)
                active[:, 4, 0] = -torch.inf
            for pitch, og, save in ((4096, dense, True), (8704, gate, False)):
                out = self.act(row+1, 4096)
                values = torch.full((row+1, 4096), torch.nan, dtype=torch.bfloat16)
                expected, gated = torch.empty_like(values[0]), torch.empty(4096)
                t = host_ptrs(*out, og[0], parts, values, expected, gated, dense[row])
                self.lib.attention(t, row, pitch, stride, last, save)
                if save:
                    self.same(values[row], expected)
                else:
                    self.assertTrue(values.isnan().all())
                self.check_quant(out, row, gated)
        self.same(raw, frozen)
        STATS["v6_merge"] = dict(elements=self.elements, bit_mismatches=0, cases=len(cases),
                                 strides=[4096, 8704], swa_splits_p512=17)

    def test_swa_short_schedule(self):
        splits = torch.arange(WINDOW//32)
        positions = [*range(WINDOW + 1), 4095, 4096, 262144, 524288, 1048576]
        for m in NATIVE_M:
            # Arbitrary slot order. At M=32 include an ancestor in the
            # opposite CTA for every candidate in the first 16 slots.
            depth = torch.arange(m-1, -1, -1, dtype=torch.int32)
            hits = torch.empty(m, len(splits), dtype=torch.int32)
            for p in positions:
                hits.zero_()
                self.lib.schedule(p, m, ctypes.c_void_p(depth.data_ptr()), ctypes.c_void_p(hits.data_ptr()))
                expected = splits * 32 <= p + depth[:, None]
                self.assertTrue(torch.equal(hits, expected.int()), (p, m))
        STATS["v6_swa"] = dict(positions=len(positions), native_m=NATIVE_M, missing_or_duplicate=0)

    def test_weight_order_and_split_down(self):
        # Feed the actual lookahead schedule to the lane-table reconstruction,
        # then check both halves against an uncentered serial projection.
        schedules = 0
        for k in (4096, DIM, FFN):
            n, groups = (64 if k == DIM else 32), k // 256
            q = torch.randint(16, (n, groups, 256), dtype=torch.uint8, generator=self.gen)
            packed = q[..., :128] | (q[..., 128:] << 4)
            fetched = torch.empty_like(packed)
            for prefetch, splits in product((False, True), (1, 2) if k == FFN else (1,)):
                fetched.fill_(255)
                self.lib.weights(ctypes.c_void_p(packed.data_ptr()), ctypes.c_void_p(fetched.data_ptr()),
                                 n, groups, splits, prefetch)
                self.same(fetched, packed)
                schedules += 1
            x = torch.randint(-127, 128, (STAGE, groups, 256), dtype=torch.int8, generator=self.gen)
            independent = torch.stack([(q.int()*row.int()).sum(-1, dtype=torch.int32).T for row in x], 1)
            if k != FFN:
                self.same(imma_group_dots(x, fetched, 8 if k == DIM else 4), independent)
                continue
            sc = (torch.rand(n, groups, generator=self.gen)*.25).half()
            off = (torch.randn(n, groups, generator=self.gen)*2-8).half()
            act = torch.rand(STAGE, generator=self.gen).half()
            fp, bf = ordered_projection(independent, x, sc, off, act)
            workspace = torch.empty(1 + groups//2, STAGE, DIM)
            for m in build_ext.IMMA_M:
                sums = x[:m].sum(-1, dtype=torch.int32)
                for warps in (1, 2, 4):
                    dots = imma_group_dots(x[:m], fetched, warps)
                    self.same(dots, independent[:, :m])
                    actual = torch.full((m, DIM), torch.nan)
                    rounded = actual.bfloat16()
                    t = host_ptrs(dots, sums, sc, off, act, workspace.fill_(torch.nan), actual, rounded)
                    self.lib.down(t, m, n)
                    self.same(actual[:, :n], fp[:m])
                    self.same(rounded[:, :n], bf[:m])
                    self.assertTrue(actual[:, n:].isnan().all())
        STATS["v6_imma"] = dict(elements=self.elements, bit_mismatches=0, weight_schedules=schedules,
                                down_split_k=2, groups_per_half=FFN//512, tested_columns=n)


def cpu_stage_global(bank, k, v):
    """Model qkv_cache after K normalization, including the private packed tail."""
    n = k.size(-2)
    window = bank[0].size(-2) - STAGE
    for i, data in enumerate((k, v)):
        if window == 0:
            encoded = pack_q4(data)
            for dst, part in zip(bank[2+2*i:4+2*i], encoded):
                base = dst.size(-2) - STAGE
                dst[..., base:base+n, :].copy_(part)
            data = unpack_q4(*encoded)
        bank[i][..., window:window+n, :].copy_(data)


def cpu_commit_global(bank, p, slots):
    if bank[0].size(-2) == STAGE:
        for t in bank[2:]:
            t[..., p:p+len(slots), :].copy_(t[..., -STAGE:, :].index_select(-2, slots))
    else:
        cpu_write_global(bank, p, *(t[:, -STAGE:].index_select(1, slots) for t in bank[:2]))


def cpu_write_global(bank, p, k, v):
    window = bank[0].size(1) - STAGE
    n = k.size(1)
    copied = min(n, max(0, window-p))
    for i, x in enumerate((k, v)):
        if copied:
            bank[i][:, p:p+copied].copy_(x[:, :copied])
        if n > copied:
            for target, packed in zip(bank[2+i*2:4+i*2], pack_q4(x[:, copied:])):
                target[:, p+copied-window:p+n-window].copy_(packed)


def cpu_read_global(bank, start, end):
    window = bank[0].size(1) - STAGE
    parts = []
    for i in range(2):
        x = bank[i][:, start:min(end, window)]
        if end > window:
            archive = (t[:, max(0, start-window):end-window] for t in bank[2+i*2:4+i*2])
            x = torch.cat((x, unpack_q4(*archive)), 1)
        parts.append(x)
    return tuple(parts)


def check_suffix_prefill(n, cuts, window, cold_chunk=1024, *, quantized=False):
    """Run the public prefill APIs with SWA then Global, substituting projections and native KV I/O."""
    from muse_w4a8_engine import MuseGlimmerLayerW4A8

    def qkvg(h):
        assert quantized or h.size(1) > 1  # legacy singleton must never select decode GEMV
        return torch.cat((h, h[..., :8704-DIM]), -1)

    gen = torch.Generator().manual_seed(427)
    ids = torch.arange(n)
    embeddings = torch.randn(n, DIM, generator=gen).bfloat16()
    layers = [MuseGlimmerLayerW4A8(i, bool(i)) for i in range(2)]
    for layer in layers:
        layer.input_layernorm, layer.post_attention_layernorm = torch.rand(2, DIM, generator=gen)
        layer.pre_feedforward_layernorm, layer.post_feedforward_layernorm = torch.rand(2, DIM, generator=gen)
        layer.qkvg_proj = SimpleNamespace(forward=qkvg)
        layer.o_proj = SimpleNamespace(forward=lambda h: F.pad(h, (0, DIM-4096)))
        layer.gate_up_proj = SimpleNamespace(forward=lambda h: h.repeat(1, 1, 6))
        layer.down_proj = SimpleNamespace(forward=lambda h: h[..., :DIM].contiguous())

    # With interpreter fusion enabled, compare cold BF16 + standalone quant
    # against the four fused inputs in every replayed layer. The stand-ins
    # consume dequantized rows so any stale buffer can affect KV and taps.
    chunks = []
    scratch = None

    def allocate(x):
        nonlocal scratch
        scratch = prefill._quant_scratch(x.size(1), x.device)
        chunks.append([])
        return scratch

    def quant_projection(fn):
        def apply(codes, scale, sums):
            assert torch.equal(sums, codes.view(codes.size(0), -1, 256).sum(2, dtype=torch.int32))
            return fn((codes.float() * scale.float()[:, None]).bfloat16()[None])

        def forward_quantized(codes, scale, sums, *, force_batched):
            width = codes.size(1)
            assert force_batched and all(a is b for a, b in zip((codes, scale, sums), scratch[width]))
            chunks[-1].append(width)
            return apply(codes, scale, sums)[0]

        return SimpleNamespace(forward=lambda h: apply(*w4.quantize_int8_act(h)),
                               forward_quantized=forward_quantized)

    if quantized:
        for layer in layers:
            for attr in ("qkvg_proj", "o_proj", "gate_up_proj", "down_proj"):
                setattr(layer, attr, quant_projection(getattr(layer, attr).forward))

    def write(bank, start, k, v):
        if len(bank) == 6:
            cpu_write_global(bank, start, k, v)
        else:
            for t, src in zip(bank, (k, v)):
                t[:, torch.arange(start, start+k.size(1)) % WINDOW] = src

    def read(bank, start, end):
        if len(bank) == 6:
            return cpu_read_global(bank, start, end)
        return tuple(t[:, torch.arange(start, end) % WINDOW] for t in bank)

    def rope(pos):
        angle = pos.float()[:, None, :, None] * torch.linspace(.001, 1., 64)
        return angle.cos(), angle.sin()

    spec = controller(taps=(0, 1))
    spec.engine = SimpleNamespace(layers=layers, embed=lambda tok: embeddings[tok], _make_rope=rope,
                                  norm_weight=None, output_multiplier=1., softcap=20.,
                                  lm_head=SimpleNamespace(forward=lambda h: h[..., :20]))
    ring = tuple(torch.zeros(2, WINDOW+STAGE, 128, dtype=torch.bfloat16) for _ in range(2))
    packed = cpu_global(n, window)
    spec._kv = (ring, packed)
    with patch("torch.cuda.device", return_value=nullcontext()), \
            patch.object(cuda, "prefill_write_q4_kv_b1", side_effect=write), \
            patch.object(prefill, "gather", side_effect=read), ExitStack() as replay:
        for t in packed:
            t.zero_()
        first, taps, _ = spec.prefill_with_taps(ids, tail_len=n, chunk_size=cold_chunk)
        expected = [t.clone() for t in (*ring, *packed)]
        if quantized:
            replay.enter_context(patch.object(prefill, "_chunk_scratch", allocate))
            replay.enter_context(patch.object(w4, "quantize_int8_act", side_effect=AssertionError("unfused")))
        for p in cuts:
            for t in (*ring, *packed):
                t.zero_()
            if p:
                _, prefix, _ = spec.prefill_with_taps(ids[:p], tail_len=p)
                assert torch.equal(prefix.view(torch.uint8), taps[:p].view(torch.uint8)), p
            else:
                spec.restore_position(0)
            seed, tail, start = spec.prefill_suffix_with_taps(
                ids[p:], p, tail_len=n, chunk_size=1024 if p else min(257, n-1))
            assert (seed, start, spec.position) == (first, p, n), p
            assert torch.equal(tail.view(torch.uint8), taps[p:].view(torch.uint8)), p
            for actual, ref in zip((*ring, *packed), expected, strict=True):
                assert torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)), p
    if quantized:
        assert chunks and all(widths == [DIM, 4096, DIM, FFN] * len(layers) for widths in chunks)
    print(f"Byte-identical KV, taps and matching seed for {n} tokens, cuts {cuts}, fused={quantized}", flush=True)


class Runner(unittest.TestCase):
    def test_q4_stage_and_serial_commit(self):
        """All 13 layers and two heads. Compare permuted paths to one-row commits."""
        with host_global_kv() as (stage, commit):
            self.check_q4_stage_and_serial_commit(stage, commit)

    def check_q4_stage_and_serial_commit(self, stage, commit):
        gen = torch.Generator().manual_seed(6214)
        cap = STAGE + 3
        bank = tuple(torch.full(shape, 17, dtype=dtype) for shape, dtype in cache_layout(cap)[1])
        serial = tuple(t.clone() for t in bank)
        raw = torch.randn(13, STAGE, 8704, generator=gen).bfloat16()
        raw[:, :, 4352:4384] = -0.361328125
        raw[:, :, 4352], raw[:, :, 4353] = -3.046875, 0.96875
        raw[0, :, 4384:4416] = torch.tensor([0., 15., .5, 1.5, 2.5, 3.5, 14.5, 7.5]).repeat(4)
        raw[1, :, 4384:4416] *= 1e-7
        # Capture exactly the same pre-Q4 K as the kernel. CPU RMSNorm can
        # reduce in a different order, independently of the Q4 operation.
        hybrid = tuple(torch.empty(shape, dtype=dtype) for shape, dtype in cache_layout(8187+STAGE, 8192)[1])
        stage(hybrid, raw)
        k, v = (t[:, :, -STAGE:].clone() for t in hybrid[:2])
        self.assertTrue(torch.equal(v, raw[:, :, 4352:4608].view(13, STAGE, 2, 128).transpose(1, 2)))
        expected = [fractional_q4_qdq(x, 32) for x in (k, v)]
        # A serial verifier only ever writes slot zero.
        for j in range(STAGE):
            stage(serial, raw[:, j:j+1])
            commit(serial, 3+j, torch.tensor([0]))
        elements = 0
        for m in SUPPORTED_M:
            # Root at the highest slot, including bit 31. Permute the remaining chain.
            path = torch.cat((torch.tensor([m-1]), torch.randperm(m-1, generator=gen)))
            order = path.argsort()
            for t in bank:
                t.fill_(17)
            stage(bank, raw.index_select(1, order))
            self.assertTrue(all((t[:, :, :cap] == 17).all() for t in bank[2:]))
            proposal = [t.index_select(2, path) for t in bank[:2]]
            for staged, ref in zip(proposal, expected):
                self.assertTrue(torch.equal(staged.view(torch.int16), ref[:, :, :m].view(torch.int16)))
            commit(bank, 3, path)
            commit(hybrid, 8187, path)
            for i, (data, staged) in enumerate(zip((k, v), proposal)):
                dst = bank[2+2*i:4+2*i]
                committed = [t[:, :, 3:3+m] for t in dst]
                for t, part, want in zip(dst, committed, pack_q4(data[:, :, :m])):
                    tail = t[:, :, cap:].index_select(2, path)
                    self.assertTrue(torch.equal(tail.view(torch.uint8), want.view(torch.uint8)))
                    self.assertTrue(torch.equal(part.view(torch.uint8), want.view(torch.uint8)))
                self.assertTrue(torch.equal(unpack_q4(*committed).view(torch.int16), staged.view(torch.int16)))
                elements += staged.numel()
                prefix = data.index_select(2, path[:5])
                confirmed = hybrid[i][:, :, 8187:8187+min(m, 5)]
                self.assertTrue(torch.equal(confirmed.view(torch.int16), prefix.view(torch.int16)))
                if m > 5:
                    suffix = pack_q4(data.index_select(2, path[5:]))
                    for t, want in zip(hybrid[2+2*i:4+2*i], suffix):
                        self.assertTrue(torch.equal(t[:, :, :m-5].view(torch.uint8), want.view(torch.uint8)))
            for t, one in zip(bank[2:], serial[2:]):
                self.assertTrue(torch.equal(t[:, :, :3+m].view(torch.uint8), one[:, :, :3+m].view(torch.uint8)))
                self.assertTrue((t[:, :, 3+m:cap] == 17).all())
        STATS["cpu_q4_stage"] = dict(backend="MSVC x64 warp emulation", m=list(SUPPORTED_M),
                                      layers=13, kv_heads=2, elements=elements, hybrid_boundary_byte_mismatches=0,
                                      meta_qdq_bit_mismatches=0, committed_bf16_bit_mismatches=0,
                                      serial_packed_byte_mismatches=0)

    def test_archive_parity_harness(self):
        """Exercise DFS rewind, permutation and host/device commits with CPU tensors."""
        for window in (0, 8192):
            with self.subTest(window=window):
                self.check_archive_parity(window)

    def check_archive_parity(self, window):
        spec = controller()
        spec.max_seq_len, spec.bf16_window = 25000, window
        spec.q4_cap = spec.max_seq_len - spec.bf16_window
        spec.packed = tuple(t[None] for t in cpu_global(spec.max_seq_len, spec.bf16_window))
        spec.k_bf16, spec.v_bf16, spec.k_q4, spec.k_meta, spec.v_q4, spec.v_meta = spec.packed
        spec.ring = tuple(t.bfloat16() for t in spec.ring)
        spec._hidden = torch.empty(STAGE, 1, 4, dtype=torch.bfloat16)

        def replay():
            # Use both token and absolute depth so reversing outputs without
            # reversing the corresponding masks would fail the oracle.
            ids = (spec._tokens + spec._depth + spec.pos_buf) % spec._logits.size(1)
            spec._ids.copy_(ids)
            spec._logits.zero_().scatter_(1, ids[:, None], 1.)
            spec._hidden.copy_(ids[:, None, None])
            for data in spec.ring:
                data[0, 0, -STAGE:, 0] = ids
            k = (ids[:, None] + torch.arange(128)/31).bfloat16().expand(2, -1, -1)
            cpu_stage_global([t[0] for t in spec.packed], k, k + 1)

        def host(ring, packed, pos, slots):
            p = int(pos)
            for t in ring:
                t[:, :, (p + torch.arange(len(slots))) % WINDOW] = t[:, :, -STAGE:][:, :, slots]
            cpu_commit_global([x[0] for x in packed], p, torch.tensor(slots))

        def device(ring, packed, pos, slots, count, advance, *, capacity):
            self.assertLessEqual(int(pos+count), capacity)
            host(ring, packed, pos, slots[:int(count)].tolist())
            if advance:
                pos.add_(count)

        for graph in spec.graphs.values():
            graph.replay.side_effect = replay
        with patch.object(cuda, "kv_commit_262k_b1", side_effect=host), \
                patch.object(cuda, "kv_commit_262k_gpu_b1", side_effect=device):
            results = runner.archive_parity(spec)
        self.assertEqual({row["ctx"] for row in results}, {max(0, window-5), 24589})
        self.assertEqual(spec.pos, 24589 + 12)
        self.assertEqual(len(results), 4*(STAGE+2))
        self.assertTrue(all(row["passed"] for row in results))

    def test_hybrid_layout_and_commit(self):
        for bad in (-32, -1, 1, 31, 33, 8191):
            with self.assertRaises(ValueError):
                cache_layout(1024, bad)
            with self.assertRaises(ValueError):
                storage(1024, bf16_window=bad)
        gen = torch.Generator().manual_seed(5239)
        checks = []
        for cap, requested, p in ((19, 8192, 7), (8192, 8192, 8180), (8193, 8192, 8181),
                                  (8224, 8192, 8187), (8224, 8192, 8185),
                                  (16400, 8192, 16388), (64, 0, 0), (2048, 0, 2036)):
            w = min(requested, cap)
            pitch = cap + STAGE if w == 0 else max(1, cap-w)
            layout = cache_layout(max_seq_len=cap, bf16_window=requested)[1]
            self.assertEqual(layout, (((13, 2, w+STAGE, 128), torch.bfloat16),)*2 +
                             (((13, 2, pitch, 64), torch.uint8), ((13, 2, pitch, 8), torch.float16))*2)
            bank = cpu_global(cap, requested)
            for t in bank:
                t.fill_(21)
            k, v = torch.randn(2, 2, p+STAGE, 128, generator=gen).bfloat16()
            cpu_write_global(bank, 0, k[:, :p], v[:, :p])
            cpu_stage_global(bank, k[:, p:], v[:, p:])
            before = [t.clone() for t in bank]
            slots = torch.tensor([31, 0, 19, 3, 24, 5, 15, 16, 2, 30, 1, 6])
            chosen = [t[:, p:].index_select(1, slots) for t in (k, v)]
            cpu_commit_global(bank, p, slots)
            serial = [t.clone() for t in before]
            for j, slot in enumerate(slots.tolist()):
                for i in range(2):
                    raw = (k, v)[i][:, p+slot]
                    if p+j < w:
                        serial[i][:, p+j] = raw
                    else:
                        code, meta = pack_q4(raw)
                        serial[2+2*i][:, p+j-w] = code
                        serial[3+2*i][:, p+j-w] = meta
            for got, ref in zip(bank, serial):
                self.assertTrue(torch.equal(got.view(torch.uint8), ref.view(torch.uint8)))
            for i, actual in enumerate(cpu_read_global(bank, 0, p+len(slots))):
                ref = torch.cat(((k, v)[i][:, :p], chosen[i]), 1)
                if ref.size(1) > w:
                    ref[:, w:] = fractional_q4_qdq(ref[:, w:], 32)
                self.assertTrue(torch.equal(actual.view(torch.int16), ref.view(torch.int16)))
                self.assertTrue(torch.equal(bank[i][:, w:], before[i][:, w:]))
            if w == cap:
                self.assertTrue(all(torch.equal(t, orig) for t, orig in zip(bank[2:], before[2:])))
            checks.append(dict(capacity=cap, window=w, prefix=p, count=len(slots)))
        STATS["hybrid_commit"] = dict(cases=checks, bit_mismatches=0)

    @staticmethod
    def attention_controller(window):
        spec = controller()
        spec.bf16_window = window
        spec._kv = [tuple(torch.empty(2, WINDOW + STAGE, 128, dtype=torch.bfloat16) for _ in range(2)), None, None,
                    cpu_global(16384, spec.bf16_window)]
        spec._act = (torch.empty(STAGE*4096, dtype=torch.int8), torch.empty(STAGE, dtype=torch.half),
                     torch.empty(STAGE*16, dtype=torch.int32))
        spec._arena = None
        return spec

    def test_global_stage_oracle(self):
        """The runner must reject raw BF16 self and re-encoded metadata in pure Q4."""
        spec = self.attention_controller(0)
        spec._q = spec._og = None

        def stage(raw, bank, *unused):
            k = rms_norm_fp32(raw[:, 4096:4352].view(-1, 2, 128), None, 1e-5).transpose(0, 1)
            v = raw[:, 4352:4608].view(-1, 2, 128).transpose(0, 1)
            cpu_stage_global(bank, k, v)
            if fault == "raw":
                bank[1].copy_(v)
            elif fault == "repack":
                bank[5][:, -STAGE:].copy_(pack_q4(bank[1])[1])

        with patch.object(cuda, "qkv_cache_262k_m_b1", stage):
            for fault in (None, "raw", "repack"):
                self.assertEqual(runner.global_stage_check(spec)["passed"], fault is None)

    def test_bf16_attention_model(self):
        """Run the bounded CPU model on the same banks and inputs as the SDPA diagnostic."""

        def model(q, og, bank, pos, mask, depth, codes, scales, sums, scratch, output):
            p, packed = pos.item(), len(bank) == 6
            if packed:
                def rows(x, stage):
                    parts = [x, stage]
                    if spec.bf16_window:
                        parts.append(unpack_q4(*pack_q4(stage)))
                    return torch.cat(parts, 1)
                k, v = (rows(x, b[:, -STAGE:]) for x, b in zip(cpu_read_global(bank, 0, p), bank[:2]))
            else:
                k, v = bank
            depths = depth.tolist()
            for row, bits in enumerate(mask.tolist()):
                path = sorted((i for i in range(len(q)) if bits >> i & 1), key=depths.__getitem__)
                for kv in range(2):
                    heads = slice(16*kv, 16*(kv+1))
                    output[row, heads] = tiled_cpu(q[row, heads], k[kv], v[kv], p, path, packed,
                                                   spec.bf16_window)

        with patch.object(cuda, "attention_swa_ring_tree_m_b1", model), \
                patch.object(cuda, "attention_global_q4_tree_m_b1", model):
            for window in (0, 8192):
                spec = self.attention_controller(window)
                reports = runner.attention_checks(spec)
                self.assertEqual(len(reports), 14)
                self.assertTrue(all(rec["passed"] for rec in reports), reports)
                STATS.setdefault("cpu_bf16_attention_vs_sdpa", []).extend(
                    dict(row, bf16_window=window) for row in reports)

    def test_attention_parity_harness(self):
        """Exercise the reference and physical banks using a separate masked CPU product."""

        def masked(q, og, bank, pos, mask, depth, codes, scales, sums, scratch, output):
            m, p = len(q), pos.item()
            packed = len(bank) == 6
            first = 0 if packed else max(0, p - WINDOW)
            prefix = torch.arange(first, p)
            past = cpu_read_global(bank, 0, p) if packed else [t.index_select(1, prefix % WINDOW) for t in bank]
            stage = [t[:, -STAGE:][:, :m] for t in bank[:2]]
            visible = prefix[None] > p + depth[:, None] - WINDOW if not packed else (
                torch.ones(m, p, dtype=torch.bool))
            nodes = (mask.int()[:, None] & (1 << torch.arange(m))) != 0
            if packed and spec.bf16_window:
                committed = nodes & ~torch.eye(m, dtype=torch.bool) & (p + depth >= spec.bf16_window)
                nodes = torch.cat((nodes & ~committed, committed), 1)
                stage = [torch.cat((x, fractional_q4_qdq(x, 32)), 1) for x in stage]
            visible = torch.cat((visible, nodes), 1)
            k, v = (torch.cat((before, current), 1) for before, current in zip(past, stage))
            dot = q.float().view(m, 2, 16, 128) @ k.float().transpose(1, 2)
            prob = (dot / 128**.5).masked_fill(~visible[:, None, None, :], -torch.inf).softmax(-1)
            output.copy_((prob @ v.float()).view_as(q))

        with patch.object(cuda, "attention_swa_ring_tree_m_b1", masked), \
                patch.object(cuda, "attention_global_q4_tree_m_b1", masked):
            for window in (0, 8192):
                spec = self.attention_controller(window)
                reports = runner.attention_checks(spec)
                self.assertEqual(len(reports), 14)
                self.assertTrue(all(rec["passed"] for rec in reports), reports)
        self.assertFalse(torch.cuda.is_initialized())

    def test_snapshot_and_eagle_decoder(self):
        from eagle3_muse.spec_decoder import SpecDecoder
        from eagle3_muse.tree import Tree
        spec = controller(2048)
        spec.max_seq_len = 262144
        spec.logits_buf = spec._logits[:1]
        spec.logits_buf.fill_(3.)
        spec._hidden[0].fill_(12)
        prompt = [1]*2048
        saved = runner.SavedPrefix(spec, prompt, 10, spec._hidden[0])
        original = spec.ring[0].clone()
        spec.ring[0][:, :, :4].zero_()
        spec._hidden.zero_()
        spec.logits.zero_()
        spec._position = 2053
        spec.pos_buf.fill_(2053)
        seed, h = saved.prefill(prompt)
        self.assertEqual((seed, spec.pos, spec.pos_buf.item()), (10, 2048, 2048))
        self.assertTrue(torch.equal(original, spec.ring[0]))
        self.assertTrue((h == 12).all() and (spec.logits == 3).all())
        with self.assertRaises(ValueError):
            saved.prefill([2])
        parents = [-1, 0, 0, 2]
        tree = Tree(*runner.inputs([10, 20, 30, 40], parents, "cpu"),
                    torch.tensor(parents, dtype=torch.int32))
        draft = SimpleNamespace(m=4, mode="tree", prefill=Mock(), propose=Mock(return_value=tree))
        spec.graphs[4].replay.side_effect = lambda: spec._ids[:4].copy_(
            torch.tensor([30, 98, 40, 50]))
        with patch.object(cuda, "kv_commit_262k_b1") as copy:
            ids, timing = SpecDecoder(saved, draft).generate(prompt, max_new=4)
            self.assertEqual(ids, [10, 30, 40, 50])
            self.assertEqual(timing["cycles"], 1)
            self.assertEqual(copy.call_args.args[-1], [0, 2, 3])
        self.assertEqual(spec.position, 2051)
        saved.prefill(prompt)
        self.assertEqual(spec.position, 2048)

    def test_prefill_path_with_cpu_cache(self):
        # Execute the real chunk scheduler, layer math and SDPA against an
        # independent dense reference, replacing just GPU projection and KV I/O.
        from muse_w4a8_engine import MuseGlimmerLayerW4A8
        p, n = 2046, 5
        g = torch.Generator().manual_seed(822)
        def random_tensor(*dims):
            return torch.randn(dims, generator=g).bfloat16()

        def write(bank, p, k, v):
            if len(bank) == 6:
                cpu_write_global(bank, p, k, v)
            else:
                for t, value in zip(bank, (k, v)):
                    t[:, torch.arange(p,p+n) & 2047] = value

        def read(bank, start, end):
            if len(bank) == 6:
                return cpu_read_global(bank, start, end)
            return tuple(t[:, torch.arange(start, end) & 2047] for t in bank)

        for window in (None, 8192, 2048, 0):
            packed = window is not None
            layer = MuseGlimmerLayerW4A8(int(packed), packed)
            layer.input_layernorm = layer.post_attention_layernorm = torch.ones(DIM)
            layer.pre_feedforward_layernorm = layer.post_feedforward_layernorm = torch.ones(DIM)
            raw = random_tensor(1, n, 8704)
            layer.qkvg_proj = SimpleNamespace(forward=lambda h: raw)
            layer.o_proj = SimpleNamespace(forward=lambda y: F.pad(y, (0, DIM-4096)))
            layer.gate_up_proj = SimpleNamespace(forward=lambda h: h.repeat(1, 1, 6))
            layer.down_proj = SimpleNamespace(forward=lambda h: h[..., :DIM])
            k, v = random_tensor(2, p+n, 128), random_tensor(2, p+n, 128)
            if packed:
                bank = cpu_global(p+n, window)
                cpu_write_global(bank, 0, k[:, :p], v[:, :p])
                if window < p:
                    for t in (k, v):
                        t[:, window:p] = fractional_q4_qdq(t[:, window:p], 32)
            else:
                bank = tuple(F.pad(t[:, :p], (0,0,0,WINDOW+STAGE-p)) for t in (k,v))
            layer.k_cache, layer.v_cache = k[None], v[None]
            x = random_tensor(1, n, DIM)
            theta = torch.randn(1, 1, n, 64, generator=g)
            ref = SimpleNamespace(layers=[layer], embed=lambda _: x,
                                  _make_rope=lambda _: (theta.cos(), theta.sin()))
            delta = torch.arange(p,p+n)[:, None] - torch.arange(p+n)[None]
            mask = (delta>=0)[None, None]
            if packed:
                expected = runner.eager_global(layer, x, p, mask, window, proposal=False)
            else:
                expected = layer.forward(x, p, theta.cos(), theta.sin(), mask, mask & (delta<WINDOW)[None, None])
            with patch.object(cuda, "prefill_write_q4_kv_b1", side_effect=write), \
                    patch.object(prefill, "gather", side_effect=read):
                taps = {0: torch.empty(DIM, dtype=torch.bfloat16)}
                original = tuple(t.clone() for t in bank)
                out = prefill.run_chunk(ref, [bank], torch.ones(1, n), p, taps)
                dst = torch.zeros(3, 5, DIM, dtype=torch.bfloat16)
                prefill.run_chunk(ref, [original], torch.ones(1, n), p, {0: dst[:, 3]}, tap_slice=slice(1, 4))
                self.assertTrue(torch.equal(dst[:, 3], expected[0, 1:4]))
                self.assertFalse(dst[:, [0, 1, 2, 4]].any())
            self.assertTrue(torch.equal(out, expected[:, -1:]))
            self.assertTrue(torch.equal(taps[0], expected[0, -1]))
            for actual, dense in zip(read(bank, p, p+n), (k,v)):
                self.assertTrue(torch.equal(actual, dense[:, p:]))

    def test_suffix_sdpa_and_kv_on_cpu(self):
        check_suffix_prefill(700, (0, 1, 500, 699), window=0)
        check_suffix_prefill(2112, (1024, 2048), window=1056, cold_chunk=1000)

    def test_prefill_cache_order(self):
        self.assertEqual(prefill.PREFILL_SDPA_LIMIT, 0)
        for p, n in ((0, 1), (0, 1024), (1, 64), (500, 200), (1024, 1024), (2048, 64), (3071, 4)):
            raw = torch.randn(1, n, 8704, generator=torch.Generator().manual_seed(p)).bfloat16()
            cos = torch.ones(1, 1, n, 64)
            for packed in (False, True):
                with self.subTest(p=p, n=n, packed=packed):
                    layer = SimpleNamespace(is_global=packed, q_scale=3.87,
                                            qkvg_proj=SimpleNamespace(forward=lambda h: raw),
                                            o_proj=SimpleNamespace(forward=lambda h: h))
                    bank = object()
                    calls = Mock()
                    calls.stream.return_value = torch.zeros(n, 32, 128, dtype=torch.bfloat16)
                    with patch.object(cuda, "prefill_write_q4_kv_b1", calls.write), \
                            patch.object(prefill, "stream", calls.stream):
                        prefill._attend(layer, bank, raw, p, cos, torch.zeros_like(cos))
                    order = ["write", "stream"] if packed else ["stream", "write"]
                    self.assertEqual([c[0] for c in calls.mock_calls], order)
                    q, k, v, src, start = calls.stream.call_args.args
                    self.assertEqual((src, start, q.shape), (bank, p, (n, 32, 128)))
                    self.assertTrue(q.is_contiguous() and k.is_contiguous() and v.is_contiguous())
                    self.assertTrue(torch.equal(v, raw[0, :, 4352:4608].view(n, 2, 128).transpose(0, 1)))
                    calls.write.assert_called_once_with(bank, p, k, v)

    def test_sdpa_diagnostic_limit(self):
        self.assertEqual(engine.SDPA_LIMIT, 3072)
        spec = controller(p=3071)
        spec.max_seq_len = 4096
        tokens = torch.tensor([1])
        layout = (mask_tensor([1]), torch.zeros(1, dtype=torch.int32))
        with patch.object(spec, "_launch") as launch:
            spec.verify_step_sdpa(tokens, *layout)
            launch.assert_called_once_with(1, [0])
            spec.restore_position(3072)
            with self.assertRaisesRegex(ValueError, "SDPA diagnostic"):
                spec.verify_step_sdpa(tokens, *layout)

    def test_xhigh_needle(self):
        chat = runner.Chat(runner.MODEL)
        prompt, offset = chat.needle()
        self.assertEqual(len(prompt), 262144)
        self.assertEqual(offset, 65536)
        text = chat.decode(prompt)
        self.assertEqual(text.count(runner.NEEDLE), 1)
        self.assertIn("Reasoning strength: 512.", text)
        self.assertTrue(text.endswith("<|start|>assistant"))
        ids = chat.encode(" to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>437<|eot|>")
        self.assertEqual(runner.reply_only(chat, ids),
                         dict(used_self_channel=True, completed=True, answer="437"))

    def test_strict_bits(self):
        logits = torch.tensor([[0., 1., 2.]])
        changed = logits.clone()
        changed[0, 0] = -0.
        h = torch.zeros(1, 3, 4, dtype=torch.bfloat16)
        ids = torch.tensor([2])
        self.assertTrue(runner.compare(logits, logits, h, h, ids)["passed"])
        failure = runner.compare(logits, changed, h, h, ids)
        self.assertEqual(failure["max_abs_diff"], 0.)
        self.assertFalse(failure["passed"])
        self.assertFalse(runner.compare(logits, logits, h, h+1, ids)["passed"])
        for comparison in ("prefill", "sdpa_diagnostic_vs_eager", "graph_vs_serial_M1"):
            self.assertFalse(runner.compare(logits, changed, h, h, ids, comparison=comparison)["passed"])
        result = runner.compare(logits, changed, h, h+1, ids, comparison="graph_vs_eager")
        self.assertTrue(result["passed"])
        self.assertFalse(result["bitwise_equal"])
        self.assertEqual((result["mismatched_fp32"], result["mismatched_bf16_taps"]), (1, h.numel()))
        for value in (float("-inf"), float("nan"), 3.):
            changed[0, 0] = value
            self.assertFalse(runner.compare(logits, changed, h, h, ids, comparison="graph_vs_eager")["passed"])
        with self.assertRaisesRegex(SystemExit, "GPU access disabled"), patch.object(sys, "argv", ["runner"]):
            runner.main()
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == "__main__":
    torch.set_num_threads(min(4, torch.get_num_threads()))
    result = unittest.main(verbosity=2, exit=False).result
    STATS.update(tests_run=result.testsRun, cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                 torch_cuda_initialized=torch.cuda.is_initialized(),
                 passed=result.wasSuccessful() and not torch.cuda.is_initialized())
    if result.testsRun == unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]).countTestCases():
        runner.save(HERE / "cpu_validation.json", STATS)
    print(json.dumps(STATS, indent=2))
    if STATS["passed"] and {"cpu_bf16_vs_serial", "cpu_imma_vs_serial", "hybrid_commit"} <= STATS.keys():
        attention = STATS["cpu_bf16_vs_serial"]
        imma = STATS["cpu_imma_vs_serial"]
        mismatches = attention["bit_mismatches"] + imma["bit_mismatches"]
        elements = sum(attention["elements"].values()) + sum(imma["elements"].values())
        print(f"CPU serial M=1 parity: {sum(attention['elements'].values()):,} attention BF16 values, "
              f"{sum(imma['elements'].values()):,} IMMA values, {mismatches} bit mismatches "
              f"({100. * (elements-mismatches)/elements:.3f}% bitwise parity)")
    if STATS["passed"] and "cpu_q4_stage" in STATS:
        print(f"CPU Q4 staging M=1..32: {STATS['cpu_q4_stage']['elements']:,} K/V values, "
              "0 bit mismatches vs Meta and committed BF16, 0 packed byte mismatches vs serial M=1")
    if "defaults" in STATS:
        print(f"Defaults: bf16_window = {STATS['defaults']['bf16_window']}, "
              f"get_imma_small_n_warps() = {STATS['defaults']['imma_small_n_warps']}")
    print("CUDA initialized:", torch.cuda.is_initialized())
    raise SystemExit(0 if STATS["passed"] else 1)
