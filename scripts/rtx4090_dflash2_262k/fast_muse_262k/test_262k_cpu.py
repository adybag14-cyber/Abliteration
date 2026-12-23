"""CPU build and regression suite. Direct invocation rebuilds unless --no-build is given."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

from contextlib import nullcontext
import ctypes
import hashlib
import json
from pathlib import Path
import random
import re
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
from fast_muse_262k import build_ext, long_spec_engine as engine, prefill
from fast_muse_262k import verify_and_bench_262k as runner
from fast_muse_262k.layout import (
    DFLASH2_TAPS, DIM, FFN, GIB, LAYERS, NATIVE_M, STAGE, SUPPORTED_M, TAPS, VOCAB, WINDOW,
    _validate_layout, cache_layout, linear_layout, mask_tensor, native_rows, pack_q4, storage,
    tree_layout, unpack_q4,
)
from fast_muse_262k.long_spec_engine import MuseGlimmer262KSpecEngine, cuda
from muse_w4a8_engine import fractional_q4_qdq

STATS = {}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_interpreter():
    """Execute both streaming variants, including their partial last query tile.

    Q=0 makes the exact output the mean of the visible values. Use a FP32
    store to inspect the accumulator before the interpreter's BF16 truncation.
    """
    assert os.environ["TRITON_INTERPRET"] == "1"
    for packed in (True, False):
        p, n = (53 if packed else 2171), 35
        end = p + n
        q = torch.zeros([n, 32, 128], dtype=torch.bfloat16)
        val = ((torch.arange(end)[:, None] % 7) + (torch.arange(128)[None, :] % 16) - 10).bfloat16()
        if packed:
            kc, km = pack_q4(val)
        else:
            kc = torch.full((WINDOW + STAGE, 128), float("nan"), dtype=torch.bfloat16)
            kc[torch.arange(p - WINDOW, p) & 2047] = val[p-WINDOW:p]
            km = kc
        out = torch.zeros_like(q, dtype=torch.float32)
        prefill._prefill_attention[(2, 1)](
            q, val[p:], val[p:], kc, km, kc, km, out, p, n, kc.size(0), packed,
            prefill.BLOCK_M, prefill.BLOCK_N, num_warps=prefill.WARPS, num_stages=1)
        want = torch.stack([val[(0 if packed else i+1-WINDOW):i+1].float().mean(0)
                            for i in range(p, end)])
        torch.testing.assert_close(out[:, 0], want, rtol=0, atol=0)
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
        self.assertEqual(cuda.WIDE_GLOBAL_BYTES, 54272)
        self.assertEqual(report["wide_swa_attention_shared_bytes"], 36864)
        self.assertEqual(report["spill_stores_bytes"] + report["spill_loads_bytes"], 0)
        self.assertEqual(report["kernels"], len(report["registers"]))
        self.assertTrue(all(callable(getattr(cuda, name)) for name in build_ext.EXPORTS))
        projections, packed, swa, softcap = build_ext.check_resources(
            binary, os.environ.copy(), report["registers"], detailed=True)
        self.assertEqual(packed, report["global_attention"])
        self.assertEqual(swa, report["swa_attention"])
        self.assertEqual(softcap, report["softcap"])
        self.assertEqual(projections, report["projections"])
        self.assertTrue(all(v["registers"] <= 64 for v in projections))
        self.assertEqual(len(projections), 28)
        self.assertEqual({(v["m"], v["k"]) for v in projections if v["imma_s32"]},
                         {(m, k) for m in (8, 12, 16, 24, 32) for k in (4096, DIM, FFN)})
        for v in projections:
            self.assertEqual(bool(v["mixed_dp4a"]), v["m"] <= 6)
            self.assertGreater(v["streaming_loads"], 0)
        for narrow, mma, regs in ((packed, 16, 64), (swa, 32, 80)):
            for stage, kernel in ((16, narrow), (32, narrow["wide"])):
                self.assertEqual(kernel["max_stage"], stage)
                self.assertEqual((kernel["qk_mma"], kernel["pv_mma"]), (mma, mma))
                self.assertEqual((kernel["bf16_mma"], kernel["tf32_mma"], kernel["block_barriers"]),
                                 (2 * mma, 0, 1))
                self.assertGreaterEqual(kernel["streaming_loads"], 2)
                self.assertLessEqual(kernel["registers"], regs)
                if narrow is packed:
                    self.assertEqual(kernel["probability_transposes"], 4)
        self.assertEqual(len(softcap), 2 * len(NATIVE_M))
        for variant in softcap:
            self.assertEqual(variant["id_stores"], 1)
            self.assertEqual(bool(variant["logits_stores"]), variant["save_logits"])
        self.assertEqual((cuda.SPLITS, cuda.PART, cuda.STRIDE, cuda.STAGE), (128, 132, 2080, 32))
        STATS["binary_sha256"] = sha(binary)
        STATS["kernel_count"] = report["kernels"]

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

    def test_binding_guards(self):
        x = torch.zeros(1)
        for fn, args in (
            (cuda.qkv_cache_262k_m_b1, (x, [x, x], x, x, x, x)),
            (cuda.attention_swa_ring_tree_m_b1, (x, x, [x, x], *([x] * 8))),
            (cuda.attention_global_q4_tree_m_b1, (x, x, [x] * 4, *([x] * 8))),
            (cuda.prefill_write_q4_kv_b1, ([x, x], 0, x, x)),
            (cuda.kv_commit_262k_b1, ([x, x], [x] * 4, x, [0])),
            (cuda.kv_commit_262k_gpu_b1, ([x, x], [x] * 4, x, x, x, True)),
            (cuda.gather_262k_b1, ([x, x], 0, 1, x, x)),
            (cuda.softcap_argmax_m_b1, (x, None, x)),
        ):
            with self.subTest(fn=fn.__name__), self.assertRaisesRegex(RuntimeError, "CUDA tensor"):
                fn(*args)
        self.assertFalse(torch.cuda.is_initialized())

    def test_triton_sm89_offline(self):
        import triton
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource

        fn = prefill._prefill_attention
        stats = {}
        # Pass the target explicitly, so Triton never asks a device about its architecture.
        with tempfile.TemporaryDirectory(dir=HERE) as tmp, patch.dict(os.environ, TRITON_CACHE_DIR=tmp):
            for packed in (False, True):
                sig = ["*bf16"]*3 + (["*u8", "*fp16"]*2 if packed else ["*bf16"]*4)
                sig += ["*bf16"] + ["i32"]*3 + ["constexpr"]*3
                src = ASTSource(fn, signature=dict(zip(fn.arg_names, sig, strict=True)),
                                constexprs=dict(GLOBAL=packed, BM=prefill.BLOCK_M, BN=prefill.BLOCK_N),
                                attrs={(i,): [["tt.divisibility", 16]] for i in range(8)})
                kernel = triton.compile(src, target=GPUTarget("cuda", 89, 32),
                                        options=dict(num_warps=prefill.WARPS, num_stages=1))
                self.assertLess(kernel.metadata.shared, 99 * 1024)
                path = Path(tmp) / "stream.ptx"
                path.write_text(kernel.asm["ptx"], encoding="utf-8")
                result = subprocess.run([build_ext.CUDA / "bin/ptxas.exe", "-arch=sm_89", "-v",
                                         path, "-o", path.with_suffix(".cubin")], check=True,
                                        text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(build_ext.check_spills(result.stdout), 1)
                regs = int(re.search(r"Used (\d+) registers", result.stdout)[1])
                stats["packed" if packed else "swa"] = dict(registers=regs, shared=kernel.metadata.shared,
                                                            spill_stores=0, spill_loads=0)
        STATS["offline_triton_attention"] = stats
        self.assertFalse(torch.cuda.is_initialized())

    def test_triton_interpreter(self):
        subprocess.run([sys.executable, "-B", "-c",
                        "from fast_muse_262k.test_262k_cpu import run_interpreter; run_interpreter()"],
                       cwd=ROOT, check=True,
                       env=dict(os.environ, TRITON_INTERPRET="1", OMP_NUM_THREADS="1"))


def tile_slots(p, path, packed):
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
    return torch.where(live, mapped, stage + path[-1]).view(-1, width), live.view(-1, width)


def tiled_cpu(q, k, v, p, path, packed):
    """CPU arithmetic model, including BF16 PV operands and FP32 split updates.

    CPU matmul and exp2 approximate HMMA and MUFU. Identical tile membership
    and order are tested separately.
    """
    slots, live = tile_slots(p, path, packed)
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


def imma_group_dots(codes, packed):
    """CPU reconstruction of a 128-thread CTA from the PTX lane tables.

    Group is the batch dimension. Reconstruct the A, B and D registers
    independently of the dense dot-product oracle. Only the 16x32 @ 32x8
    integer operation itself uses a CPU matrix product.
    """
    m, groups, _ = codes.shape
    n = len(packed)
    warps = n // 8
    lane = torch.arange(32)
    r, c = lane // 4, lane % 4
    # cp.async stores 16 bytes per lane, eight rows per iteration.
    t = torch.arange(16*m)
    staged = torch.empty(groups, m*16, 16, dtype=torch.int8)
    staged[:, t ^ ((t // 16 % 2) * 4)] = codes.transpose(0, 1).reshape(groups, -1, 16)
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
        for k in (4096, DIM, FFN):
            n, groups = 32, k // 256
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
            for m in (8, 12, 16, 24, 32):
                d = imma_group_dots(x[:m], packed)
                self.assertTrue(torch.equal(d, ref[:, :m]), (k, m))
                actual, rounded = ordered_projection(d, x[:m], sc, off, act[:m])
                self.assertTrue(torch.equal(actual.view(torch.int32), fp[:m].view(torch.int32)), (k, m))
                self.assertTrue(torch.equal(rounded.view(torch.int16), bf[:m].view(torch.int16)), (k, m))
                counts["group_int32"] += d.numel()
                counts["fp32"] += actual.numel()
                counts["bf16"] += rounded.numel()
        STATS["cpu_imma_vs_serial"] = dict(k=[4096, DIM, FFN], m=[8, 12, 16, 24, 32],
                                           elements=counts, bit_mismatches=0)

    def test_long_global_cpu_stripes(self):
        """Exercise repeated full stripes and a final staged row at 4K and 262K."""
        from torch.nn.attention import SDPBackend, sdpa_kernel

        g = torch.Generator().manual_seed(262145)
        q = torch.randn(16, 128, generator=g).bfloat16()
        # Populate the CPU bank in chunks to bound the Q4 encoder workspace.
        bank = torch.empty(2, 262145, 128, dtype=torch.bfloat16)
        for dst in bank.split(4096, dim=1):
            k = torch.randn(dst[0].shape, generator=g)
            v = torch.empty_like(k).uniform_(-1, 1, generator=g)
            dst.copy_(unpack_q4(*pack_q4(torch.stack((k, v)).bfloat16())))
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
                              2200, 4093, 4096, 262144, 524288, 1048560):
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
        data = torch.randn(2, WINDOW - 3 + STAGE, 128, generator=gen).bfloat16()
        counts = {"swa": 0, "packed": 0}
        # Keep the ring wrap case, then cross a full stripe of global tiles
        # to exercise the second buffer and online rescaling within a split.
        stripe = cuda.SPLITS * cuda.GTILE
        for packed, p in ((False, WINDOW-3), (True, WINDOW-3), (True, stripe-3)):
            if p == stripe-3:
                data = torch.randn(2, p + STAGE, 128, generator=gen).bfloat16()
            bank = unpack_q4(*pack_q4(data)) if packed else data
            stage = p if packed else WINDOW
            physical = torch.full((2, stage+STAGE, 128), torch.nan, dtype=torch.bfloat16)
            physical[:, :p] = bank[:, :p]
            physical[:, stage:] = bank[:, p:]
            for m in SUPPORTED_M:
                order = rng.sample(range(m), m)
                parents = [-1]*m
                for i in range(1, m):
                    parents[order[i]] = rng.choice(order[:i])
                for masks, depths in (linear_layout(m), tree_layout(parents)):
                    for i, bits in enumerate(masks):
                        path = sorted((j for j in range(m) if bits >> j & 1), key=depths.__getitem__)
                        y = tiled_cpu(query[i], *physical, p, path, packed)
                        if packed:
                            serial = torch.cat((bank[:, :p], bank[:, p+torch.tensor(path)]), 1)
                        else:
                            serial = physical.clone()
                            for d, slot in enumerate(path[:-1]):
                                serial[:, (p+d) % WINDOW] = physical[:, stage+slot]
                            serial[:, stage] = physical[:, stage+i]
                        ref = tiled_cpu(query[i], *serial, p+depths[i], [0], packed)
                        self.assertTrue(torch.isfinite(y).all())
                        self.assertTrue(torch.equal(y.view(torch.int16), ref.view(torch.int16)),
                                        (packed, m, path))
                        counts["packed" if packed else "swa"] += y.numel()
        STATS["cpu_bf16_vs_serial"] = dict(prefix=WINDOW-3, packed_prefixes=[WINDOW-3, stripe-3],
                                          m=list(SUPPORTED_M), elements=counts,
                                          layouts=["linear", "tree"], bit_mismatches=0)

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
        # Read only the safetensors headers. Account for norm conversion and RoPE.
        ckpt = runner.MODEL
        config = json.loads((ckpt / "config.json").read_text())["text_config"]
        self.assertEqual(config["layer_types"], (["sliding_attention"] * 3 + ["full_attention"]) * 13)
        self.assertEqual(config["layer_rope_theta"], [500000., 500000., 500000., 0] * 13)
        self.assertEqual([config[k] for k in ("max_position_embeddings", "num_attention_heads",
                                               "num_key_value_heads", "head_dim", "sliding_window")],
                         [1048576, 32, 2, 128, 2048])
        total = 64 * 4
        for shard in ckpt.glob("model-*.safetensors"):
            with shard.open("rb") as f:
                header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            for name, desc in header.items():
                if name.startswith(("lm_head.", "model.language_model.")):
                    start, end = desc["data_offsets"]
                    total += (end-start) * (2 if name.endswith("norm.weight") else 1)
        for n, packed, budget in ((262144, 1090652160, 15.5), (524288, 2181171200, 16.6)):
            s = storage(n)
            self.assertEqual(s["model_bytes"], total)
            self.assertEqual(s["swa_bytes"], 83066880)
            self.assertEqual(s["global_bytes"], packed)
            self.assertEqual(s["kv_bytes"], 83066880 + packed)
            self.assertLess(s["persistent_bytes"]/GIB, budget)
            self.assertEqual(s["persistent_bytes"], total + s["kv_bytes"] + s["scratch_bytes"])
            STATS[str(n)] = {**s, "persistent_gib": s["persistent_bytes"]/GIB}
        for invalid in (0, 1048577):
            with self.assertRaises(ValueError):
                cache_layout(invalid)


def controller(p=2047, taps=TAPS, save_logits=True):
    spec = object.__new__(MuseGlimmer262KSpecEngine)
    spec.device = torch.device("cpu")
    spec.max_seq_len, spec.supported_m = 2200, SUPPORTED_M
    spec._position, spec._pending, spec._pending_masks = p, 0, None
    spec.pos_buf = torch.tensor([p], dtype=torch.int32)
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
    spec.packed = tuple(torch.arange(2200 + STAGE).view(1, 1, -1, 1) for _ in range(4))
    spec.graphs = {m: Mock() for m in SUPPORTED_M}
    spec._native_graphs = {}
    return spec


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
        def commit(ring, packed, pos, slots, count, advance):
            # The stand-in alone inspects CPU values. Cover both layouts,
            # partial paths, a ring wrap, a short vector and an empty path.
            p, n = int(pos.numpy()[0]), int(count.numpy().reshape(-1)[0])
            cap = packed[0].size(2) - STAGE
            if not 0 < n <= min(len(slots), STAGE) or not 0 <= p <= cap - n:
                return
            src = slots[:n].long()
            if ((src < 0) | (src >= STAGE)).numpy().any():
                return
            dst = torch.arange(p, p + n)
            for bank, index in ((ring, dst % WINDOW), (packed, dst)):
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
                self.assertEqual(native.call_args.args[3].data_ptr(), slots.data_ptr())
                self.assertIs(native.call_args.args[4], count)
                dst = torch.arange(WINDOW - 1, WINDOW - 1 + m)
                for t in (*spec.ring, *spec.packed):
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
            spec.max_seq_len = spec.pos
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
        self.assertEqual(storage(262144)["scratch_bytes"], 74640068)
        self.assertEqual(storage(262144, rows=16)["scratch_bytes"], 37320036)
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
        for cap, size in ((262144, 16), (262144, 24), (262144, 32), (524288, 32)):
            with patch.object(torch, "empty", lambda shape, device, dtype:
                              empty(shape, dtype=dtype, device="meta")):
                spec = MuseGlimmer262KSpecEngine(ref, cap, supported_m=tuple(range(1, size + 1)))
            self.assertEqual(spec.kv_bytes, storage(cap)["kv_bytes"])
            self.assertEqual(spec.scratch_bytes, storage(cap, rows=size)["scratch_bytes"])
            self.assertEqual(spec._kv[3][0].shape, (2, cap + STAGE, 64))
            self.assertEqual(spec._kv[0][0].shape, (2, WINDOW + STAGE, 128))
            self.assertIsNone(ref.layers[0].k_cache)
        for m in NATIVE_M:
            with patch.object(engine, "cuda") as ext:
                spec._launch(m)
                self.assertEqual(ext.softcap_argmax_m_b1.call_args.args[1].shape, (m, VOCAB))
                self.assertEqual(ext.w4a8_dp4a_gemm_m_b1.call_count, 209)
                self.assertEqual(ext.qkv_cache_262k_m_b1.call_count, 52)
                self.assertEqual(ext.attention_swa_ring_tree_m_b1.call_count, 39)
                self.assertEqual(ext.attention_global_q4_tree_m_b1.call_count, 13)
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
            with patch.object(torch, "empty", lambda shape, device, dtype:
                              empty(shape, dtype=dtype, device="meta")):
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
        spec = controller()
        spec.verify_step(*runner.inputs([5, 6, 7, 8], [-1, 0, 0, 2], "cpu"))
        spec.graphs = {}
        spec._capture_stream = Mock()
        state = [*spec.ring, *spec.packed, spec._tokens, spec.pos_buf,
                 spec._mask, spec._depth, spec._ids, spec._hidden, spec.logits_buf]
        saved = [t.clone() for t in state]

        def warmup(m):
            for t in (*spec.ring, *spec.packed):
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


class Runner(unittest.TestCase):
    @staticmethod
    def attention_controller():
        spec = controller()
        spec._kv = [tuple(torch.empty(2, WINDOW + STAGE, 128, dtype=torch.bfloat16) for _ in range(2)), None, None,
                    tuple(torch.empty(2, 4096 + STAGE, width, dtype=dtype)
                          for width, dtype in ((64, torch.uint8), (8, torch.float16))*2)]
        spec._act = (torch.empty(STAGE*4096, dtype=torch.int8), torch.empty(STAGE, dtype=torch.half),
                     torch.empty(STAGE*16, dtype=torch.int32))
        spec._arena = None
        return spec

    def test_bf16_attention_model(self):
        """Run the bounded CPU model on the same banks and inputs as the SDPA diagnostic."""
        spec = self.attention_controller()

        def model(q, og, bank, pos, mask, depth, codes, scales, sums, scratch, output):
            p, packed = pos.item(), len(bank) == 4
            if packed:
                raw = [torch.cat((t[:, :p], t[:, -STAGE:]), 1) for t in bank]
                k, v = unpack_q4(*raw[:2]), unpack_q4(*raw[2:])
            else:
                k, v = bank
            depths = depth.tolist()
            for row, bits in enumerate(mask.tolist()):
                path = sorted((i for i in range(len(q)) if bits >> i & 1), key=depths.__getitem__)
                for kv in range(2):
                    heads = slice(16*kv, 16*(kv+1))
                    output[row, heads] = tiled_cpu(q[row, heads], k[kv], v[kv], p, path, packed)

        with patch.object(cuda, "attention_swa_ring_tree_m_b1", model), \
                patch.object(cuda, "attention_global_q4_tree_m_b1", model):
            reports = runner.attention_checks(spec)
        self.assertEqual(len(reports), 10)
        self.assertTrue(all(rec["passed"] for rec in reports), reports)
        STATS["cpu_bf16_attention_vs_sdpa"] = reports

    def test_attention_parity_harness(self):
        """Exercise the reference and physical banks using a separate masked CPU product."""
        spec = self.attention_controller()

        def masked(q, og, bank, pos, mask, depth, codes, scales, sums, scratch, output):
            m, p = len(q), pos.item()
            packed = len(bank) == 4
            first = 0 if packed else max(0, p - WINDOW)
            prefix = torch.arange(first, p)
            slots = torch.cat((prefix if packed else prefix % WINDOW,
                               torch.arange(m) + bank[0].size(1) - STAGE))
            raw = [t.index_select(1, slots) for t in bank]
            k, v = (unpack_q4(*raw[:2]), unpack_q4(*raw[2:])) if packed else raw
            visible = prefix[None] > p + depth[:, None] - WINDOW if not packed else (
                torch.ones(m, p, dtype=torch.bool))
            visible = torch.cat((visible, (mask.int()[:, None] & (1 << torch.arange(m))) != 0), 1)
            dot = q.float().view(m, 2, 16, 128) @ k.float().transpose(1, 2)
            prob = (dot / 128**.5).masked_fill(~visible[:, None, None, :], -torch.inf).softmax(-1)
            output.copy_((prob @ v.float()).view_as(q))

        with patch.object(cuda, "attention_swa_ring_tree_m_b1", masked), \
                patch.object(cuda, "attention_global_q4_tree_m_b1", masked):
            reports = runner.attention_checks(spec)
        self.assertEqual(len(reports), 10)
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
            if len(bank) == 4:
                for t, value in zip(bank, (*pack_q4(k), *pack_q4(v))):
                    t[:, p:p+n].copy_(value)
            else:
                for t, value in zip(bank, (k, v)):
                    t[:, torch.arange(p,p+n) & 2047] = value

        def read(bank, start, end):
            if len(bank) == 4:
                return tuple(unpack_q4(bank[i][:, start:end], bank[i+1][:, start:end])
                             for i in (0, 2))
            return tuple(t[:, torch.arange(start, end) & 2047] for t in bank)

        for packed in (False, True):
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
                bank = (*pack_q4(k), *pack_q4(v))
                k, v = fractional_q4_qdq(k, 32), fractional_q4_qdq(v, 32)
            else:
                bank = tuple(F.pad(t[:, :p], (0,0,0,WINDOW+STAGE-p)) for t in (k,v))
            layer.k_cache, layer.v_cache = k[None], v[None]
            x = random_tensor(1, n, DIM)
            theta = torch.randn(1, 1, n, 64, generator=g)
            ref = SimpleNamespace(layers=[layer], embed=lambda _: x,
                                  _make_rope=lambda _: (theta.cos(), theta.sin()))
            delta = torch.arange(p,p+n)[:, None] - torch.arange(p+n)[None]
            mask = (delta>=0)[None, None]
            expected = layer.forward(x, p, theta.cos(), theta.sin(), mask,
                                     mask & (delta<WINDOW)[None, None])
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
    print("CUDA initialized:", torch.cuda.is_initialized())
    raise SystemExit(0 if STATS["passed"] else 1)
