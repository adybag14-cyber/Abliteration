"""Offline contract tests. CPU arithmetic models do not execute SM89 code.

Run with CUDA_VISIBLE_DEVICES=-1. The full loader test needs about 4 GiB of
host memory including the checkpoint mapping. No target model is loaded.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))

import torch
import torch.nn.functional as F
from safetensors import safe_open

from dflash2_muse import DFlash2Engine, DFlash2SpeculativeDecoder, build_ext
from dflash2_muse import dflash2_engine as df
from fast_muse_262k.layout import DFLASH2_TAPS, linear_layout, tree_layout

BF, D, V, W = df.BF, df.D, df.VOCAB, df.WINDOW
REPORT = {"gpu_tests_run": False, "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"]}


def _reference(filename, name):
    """Read a pure reference function without importing the GPU benchmark or Triton."""
    source = (HERE / filename).read_text(encoding="utf-8-sig")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = dict(torch=torch, F=F)
    exec(compile(ast.Module(body=[node], type_ignores=[]), filename, "exec"), scope)
    return scope[name]


def _matrices(weights):
    yield "fc", weights.fc
    for i, layer in enumerate(weights.layers):
        p = f"layers.{i}."
        for name, start, end in (("q", 0, 4096), ("k", 4096, 5120), ("v", 5120, 6144)):
            yield p + f"self_attn.{name}_proj", df.Q4(*(x[start:end] for x in layer.qkv_proj))
        yield p + "self_attn.o_proj", layer.o_proj
        yield p + "mlp.gate_proj", df.Q4(*(x[:df.F] for x in layer.gate_up_proj))
        yield p + "mlp.up_proj", df.Q4(*(x[df.F:] for x in layer.gate_up_proj))
        yield p + "mlp.down_proj", layer.down_proj


def _cached_frontier(anchor, ids, scores, budget, tau, branch):
    # Independent CPU model of the one-cached-candidate-per-parent device recurrence.
    probs = F.log_softmax(scores / tau, dim=-1).tolist()
    tokens, parents, depths, slots, path = [anchor], [-1], [0], [0], [0.]
    used, frontier, masks = [set()], {}, [1]
    last = 0
    for n in range(1, budget):
        for parent in {last, n - 1}:
            if len(used[parent]) == branch:
                frontier.pop(parent, None)
                continue
            row = probs[depths[parent]][slots[parent]]
            choice = max((i for i in range(16) if i not in used[parent]), key=row.__getitem__)
            frontier[parent] = (path[parent] + row[choice], choice)
        last = max(frontier, key=lambda i: (frontier[i][0], -i))
        lp, choice = frontier[last]
        used[last].add(choice)
        used.append(set())
        tokens.append(ids[depths[last]][choice])
        parents.append(last)
        path.append(lp)
        depths.append(depths[last] + 1)
        slots.append(choice)
        masks.append(masks[last] | (1 << n))
    return tokens, parents, depths, masks


def _rotate(x, positions, weight):
    x = F.rms_norm(x.float(), (128,), weight, 1e-5).bfloat16().float()
    theta = 500000. ** (-torch.arange(64).float() / 64)
    phase = positions[:, None].float() * theta
    cos, sin = phase.cos(), phase.sin()
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1).bfloat16()


def _attention_case(pos):
    # Ring positions are absolute. Never read a masked, unwritten V row.
    size = min(pos, W)
    qpos = pos + torch.arange(16)
    pos_all = torch.arange(pos - size, pos + 16)
    q = _rotate(torch.randn(32, 16, 128).bfloat16(), qpos, torch.ones(128))
    k = _rotate(torch.randn(8, size + 16, 128).bfloat16(), pos_all, torch.ones(128))
    v = torch.empty_like(k).uniform_(-.5, .5)
    km, vm = (torch.full((8, W, 128), float("nan"), dtype=BF) for _ in range(2))
    km[:, pos_all[:size] & 2047], vm[:, pos_all[:size] & 2047] = k[:, :size], v[:, :size]
    mask = (qpos[:, None] - pos_all < W) | (pos_all >= pos)
    ref = F.scaled_dot_product_attention(
        q.float()[None], k.float().repeat_interleave(4, dim=0)[None],
        v.float().repeat_interleave(4, dim=0)[None], attn_mask=mask)[0]
    partials = []
    for split in [*range((size + 127) // 128), 16]:
        if split == 16:
            a, b = k[:, size:], v[:, size:]
            keep = torch.ones((16, 16), dtype=torch.bool)
        else:
            j = torch.arange(min(128, size - split * 128))
            slots = (pos - 1 - split * 128 - j) & 2047
            a, b = km[:, slots], vm[:, slots]
            keep = j < (torch.minimum(torch.full((16, 1), pos), 2047 - torch.arange(16)[:, None])
                        - split * 128)
            assert torch.equal(keep, mask[:, size - 1 - split * 128 - j])
        logits = (q.view(8, 64, 128).float() @ a.float().transpose(1, 2)).view(32, 16, -1) / math.sqrt(128)
        logits.masked_fill_(~keep, -math.inf)
        top = logits.amax(-1, keepdim=True)
        p = torch.exp(logits - top)
        hi = p.bfloat16().float()
        low = (p - hi).bfloat16().float()
        pv = hi.view(8, 64, -1) @ b.float() + low.view(8, 64, -1) @ b.float()
        partials.append((top, p.sum(-1, keepdim=True), pv.view(32, 16, 128)))
    tops, masses, numerators = map(torch.stack, zip(*partials))
    weights = torch.exp(tops - tops.amax(0))
    result = (weights * numerators).sum(0) / (weights * masses).sum(0)
    return (result - ref).abs().max().item(), (result.bfloat16().float() - ref).abs().max().item()


class Offline(unittest.TestCase):
    def setUp(self):
        self.assertFalse(torch.cuda.is_initialized())
        torch.random.default_generator.manual_seed(8916)

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_binary(self):
        receipt = json.loads((HERE / "build_validation.json").read_text())
        self.assertEqual(receipt["arch"], "sm_89")
        self.assertEqual(receipt["cuda_visible_devices"], "-1")
        self.assertFalse(receipt["torch_cuda_initialized"])
        self.assertEqual(Path(df.cuda.__file__).resolve(), HERE / "dflash2_cuda.pyd")
        self.assertEqual(hashlib.sha256((HERE / "build_ext.py").read_bytes()).hexdigest(),
                         receipt["builder_sha256"])
        for suffix, label in (("cu", "source"), ("pyd", "binary")):
            digest = hashlib.sha256((HERE / f"dflash2_cuda.{suffix}").read_bytes()).hexdigest()
            self.assertEqual(digest, receipt[f"{label}_sha256"])
            REPORT[f"{label}_sha256"] = digest
        self.assertEqual(tuple(receipt["exports"]), build_ext.EXPORTS)
        for name in build_ext.EXPORTS:
            self.assertTrue(callable(getattr(df.cuda, name)))
        self.assertEqual(receipt["kernels"], len(receipt["sass"]))
        self.assertEqual(receipt["compiler_warnings"] + receipt["compiler_errors"], 0)
        for name, item in receipt["sass"].items():
            self.assertLessEqual(item["registers"], 80)
            for key in ("stack_bytes", "spill_loads_bytes", "spill_stores_bytes", "local_loads", "local_stores"):
                self.assertEqual(item[key], 0)
        for pattern in ("w4a16_q4_gemm_kernelILi128", "w4a16_q4_gemm_kernelILi256",
                        "bf16_projection_kernel", "dflash2_swa_bidir_attn_kernel"):
            item, = (v for k, v in receipt["sass"].items() if pattern in k)
            self.assertGreater(min(item["streaming_loads"], item["bf16_mma"]), 0)
            if "gemm" in pattern:
                self.assertGreater(item["async_copies"], 0)
        selector, = (v for k, v in receipt["sass"].items() if "selector_lattice_tree_kernel" in k)
        self.assertGreater(selector["bf16_mma"], 0)
        # CPU rejection must happen before any device guard or stream lookup.
        host = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.w4a16_q4_gemm(host, host, host, host, host)

    def test_checkpoint_and_memory(self):
        self.assertEqual(df.TAPS, DFLASH2_TAPS)
        path = df.DRAFT_DIR / "model.safetensors"
        w = df._load_weights(df.DRAFT_DIR, torch.device("cpu"))
        layout = df.checkpoint_layout()
        names = set()
        for layer in w.layers:
            for kv, qkv in zip(layer.kv_proj, layer.qkv_proj):
                self.assertEqual(kv.data_ptr(), qkv[4096:].data_ptr())
                self.assertEqual(kv.shape[0], 2048)
        with safe_open(str(path), framework="pt", device="cpu") as f:
            payload = df._validate_checkpoint(df.DRAFT_DIR, f)
            for prefix, (q, scale, offset) in _matrices(w):
                names.add(prefix)
                raw = f.get_tensor(prefix + ".weight_packed")
                self.assertEqual(q.shape, raw.shape)
                self.assertTrue(torch.equal(scale, f.get_tensor(prefix + ".weight_scale")))
                self.assertTrue(torch.equal(offset, f.get_tensor(prefix + ".weight_offset")))
                # Independent inverse mapping. Check every byte, including all
                # fused row boundaries, without unpacking the entire model.
                for start in range(0, len(q), 512):
                    chunk = q[start:start + 512].unflatten(1, (-1, 128))
                    codes = torch.cat((chunk & 15, chunk >> 4), dim=-1)
                    restored = (codes[..., ::2] | (codes[..., 1::2] << 4)).flatten(1)
                    self.assertTrue(torch.equal(raw[start:start + len(chunk)], restored), prefix)
        self.assertEqual(names, {s.removesuffix(".weight_packed") for s in layout if s.endswith(".weight_packed")})
        self.assertEqual((len(names), len(layout)), (36, 153))
        weights = df._unique_bytes(w)
        self.assertEqual(weights, payload + 2 * (12 * D + 10 * 128))
        ring = 5 * 2 * 8 * W * 128 * 2
        self.assertEqual(ring, 40 << 20)
        b = df._Scratch("cpu")
        scratch = b.nbytes
        total = weights + ring + scratch
        self.assertLessEqual(total / df.GIB, 1.72)
        self.assertLess(scratch + df.PREFILL_ROWS * 5 * D * 2, 32 << 20)
        self.assertEqual(b.packet.numel() * b.packet.element_size(), 200)
        for group in ((b.x, b.conv, b.dyn, b.qkv, b.attn, b.partial, b.h),
                      (b.x, b.conv, b.dyn, b.gu, b.act, b.h), (b.prefill_h, b.prefill_kv),
                      (b.logits, b.gate, b.topk, b.cand_ids, b.values, b.slots_h)):
            intervals = sorted((x.data_ptr(), x.data_ptr() + x.nbytes) for x in group)
            self.assertTrue(all(a[1] <= z[0] for a, z in zip(intervals, intervals[1:])))
            self.assertTrue(all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in group))
        REPORT.update(tensors=len(layout), packed_matrices=len(names), checkpoint_bytes=payload,
                      weights_bytes=weights, ring_bytes=ring, scratch_bytes=scratch,
                      persistent_bytes=total, persistent_gib=total / df.GIB)

    def test_gemm_layout_and_rounding(self):
        dequant = _reference("verify_dflash2_acceptance.py", "dequant_hf_q4_bf16")
        reference_pack = _reference("../muse_w4a8_engine.py", "pack_q4_linear_from_hf")
        # Walk K in the actual warp, byte, nibble and fragment order. A and B
        # must cover every K once, with identical lane permutations.
        order = torch.tensor([[[half * 128 + split * 64 + lane * 16 + word * 4 + pair * 2 + x
                                for pair in range(2) for lane in range(4) for x in range(2)]
                               for half in range(2) for word in range(4)] for split in range(2)])
        self.assertTrue(torch.equal(order.flatten().sort().values, torch.arange(256)))
        for r in range(16):
            for vector in range(32):
                self.assertEqual(((32 * r + vector) ^ (r & 1)) ^ (r & 1), 32 * r + vector)
        errors = {}
        for k, rows in ((256, range(1, 17)), (768, (17, 256, 2048)), (4096, (15,)),
                        (6656, (1, 15, 16)), (19968, (16,)), (33280, (16, 33))):
            n = 16 if k < 4096 else 32
            raw = torch.randint(256, (n, k // 2), dtype=torch.uint8)
            scale = torch.empty(n, k // 256).uniform_(.0001, .003).half()
            off = torch.empty_like(scale).uniform_(-14, -1)
            weight = dequant(raw, scale, off)
            q = df.pack_q4_linear_from_hf(raw)
            self.assertTrue(torch.equal(q, reference_pack(raw)))
            a = q.unflatten(1, (-1, 128))
            w = torch.cat((a & 15, a >> 4), dim=-1)
            w = ((w.float() + off[..., None].float()) * scale[..., None].float()).bfloat16()
            self.assertTrue(torch.equal(weight, w.flatten(1)))
            worst, rel, elementwise, fp32_err = 0., 0., 0., 0.
            for m in rows:
                x = torch.randn(m, k).bfloat16()
                ref = F.linear(x, weight).float()
                tail = x[(m - 1) // 16 * 16].expand((-m) % 16, -1)
                padded = torch.cat((x, tail)).unflatten(1, (-1, 256)).float()
                # Keep one FP32 accumulator per split. A single CPU GEMM per
                # split uses the host BLAS reduction tree instead of the eight
                # ordered 16-channel accumulations per group in the kernel.
                accum = []
                for perm in order.flatten(1):
                    lhs = padded[:, :, perm].reshape(len(padded), -1, 16)
                    rhs = w[:, :, perm].reshape(n, -1, 16).float()
                    partials = torch.einsum("mti,nti->tmn", lhs, rhs)
                    z = torch.zeros((len(padded), n))
                    for tile in partials.unbind():
                        z += tile
                    accum.append(z)
                y = accum[0] + accum[1]
                if len(tail):
                    self.assertTrue(torch.equal(y[m:], y[(m - 1) // 16 * 16].expand(len(tail), -1)))
                fp32_err = max(fp32_err, (y[:m] - F.linear(x.float(), weight.float())).abs().max().item())
                diff = (ref - y[:m].bfloat16().float()).abs()
                worst = max(worst, diff.max().item())
                rel = max(rel, diff.max().item() / ref.abs().max().item())
                elementwise = max(elementwise, (diff / ref.abs().clamp_min(1e-30)).max().item())
            self.assertLess(fp32_err, .0001)
            self.assertLess(worst, .02)
            self.assertLess(rel, .001)
            errors[k] = dict(max_abs=worst, relative_inf_norm=rel, max_relative_per_element=elementwise,
                             pre_round_max_abs_vs_fp32=fp32_err, rows=list(rows))
        REPORT["cpu_layout_gemm_vs_bf16_linear"] = errors

    def test_ring_and_swa(self):
        ring = torch.full((W,), -1)
        cursor = 0
        for end in (1, 17, 128, 2047, 2048, 2049, 4096, 4097, 262144, 524288, 524303, df.MAX_POSITION):
            while cursor < end:
                pos = torch.arange(cursor, min(cursor + W, end))
                ring[pos & 2047] = pos
                cursor += len(pos)
            for i in range(16):
                keys = torch.arange(max(0, end + i - 2047), end)
                self.assertTrue(torch.equal(ring[keys & 2047], keys))
                self.assertEqual(len(keys), min(end, W - 1 - i))
        errors = {}
        for pos in (0, 17, 128, 129, 2047, 2048, 4096, 4111, 262144, 524288, df.MAX_POSITION - 16):
            fp32, bf16 = _attention_case(pos)
            self.assertLess(fp32, .0001)
            self.assertLess(bf16, .002)
            errors[pos] = dict(before_bf16=fp32, after_bf16=bf16)
        REPORT["cpu_split_attention_max_abs_vs_fp32_sdpa"] = errors

    def test_attention_fragments(self):
        # Addresses supplied by 32 lanes to ldmatrix.x4. Each octet supplies
        # all rows for one 8x8 tile. Verify the XOR swizzle, both V channel
        # halves, transposition and the 4:1 grouping with distinct coordinates.
        q = torch.arange(64 * 128).view(64, 128)
        kv = torch.arange(128 * 128).view(128, 128)
        lanes = torch.arange(32)

        def stage(x):
            vectors = x.contiguous().view(len(x), -1, 8)
            r = torch.arange(len(x))[:, None]
            dst = torch.empty_like(vectors)
            dst[r, torch.arange(vectors.shape[1]) ^ (r & 7)] = vectors
            return dst

        def fragments(tile, row, pair):
            address = (2 * pair + (lanes >> 4)) ^ (lanes & 7)
            return tile[row + (lanes & 15), address].view(4, 8, 8)

        sq, sk = stage(q), stage(kv)
        seen = torch.zeros((4, 16, 128), dtype=torch.int32)
        for warp in range(16):
            g, stripe = divmod(warp, 4)
            for j in range(8):
                lo, hi, lo2, hi2 = fragments(sq, 16 * g, j)
                a = torch.cat((torch.cat((lo, hi)), torch.cat((lo2, hi2))), 1)
                self.assertTrue(torch.equal(a, q[16*g:16*g+16, j*16:j*16+16]))
                for offset in (0, 16):
                    row = stripe * 32 + offset
                    lo, hi, lo2, hi2 = fragments(sk, row, j)
                    right = torch.cat((torch.cat((lo, lo2), 1), torch.cat((hi, hi2), 1)))
                    self.assertTrue(torch.equal(right, kv[row:row+16, j*16:j*16+16]))
            for half in (0, 64):
                sv = stage(kv[:, half:half+64])
                col = half + stripe * 16
                for j in range(8):
                    x, y, z, w = fragments(sv, j * 16, stripe).transpose(1, 2)
                    b = torch.cat((torch.cat((x, y), 1), torch.cat((z, w), 1)))
                    self.assertTrue(torch.equal(b, kv[j*16:j*16+16, col:col+16].T))
                seen[g, :, col:col+16] += 1
        self.assertTrue(torch.all(seen == 1))

    def test_grouped_convolution_and_rope(self):
        conv = _reference("verify_dflash2_acceptance.py", "grouped_conv_ref")
        rotate = _reference("../muse_w4a8_engine.py", "rotate_half_rope")
        x, residual = torch.randn(2, 16, D).bfloat16()
        dyn = torch.randn(16, 1664).bfloat16()
        base = torch.randn(2, 2, D).bfloat16()
        weight = torch.randn(D)
        for side in (0, 1):
            ref = conv(x, dyn.view(16, 2, 2, 416)[:, side], base[side])
            channels = torch.arange(D)
            ix = side * 832 + channels // 16
            h = x.float() * (base[side, 0].float() + dyn[:, ix].float())
            h[1:] += x[:-1].float() * (base[side, 1].float() + dyn[1:, ix + 416].float())
            self.assertTrue(torch.equal(h.bfloat16(), ref))
            if side:
                added = (residual.float() + h.bfloat16().float()).bfloat16().float()
                inv = torch.rsqrt(added.square().mean(1, keepdim=True) + 1e-5)
                expected = F.rms_norm((residual + ref).float(), (D,), weight, 1e-5)
                torch.testing.assert_close(added * inv * weight, expected)
        x = torch.randn(8, 16, 128).bfloat16()
        positions = torch.arange(524288, 524304)
        angle = positions[:, None].float() * 500000. ** (-torch.arange(64).float() / 64)
        w = torch.randn(128)
        norm = F.rms_norm(x.float(), (128,), w, 1e-5).bfloat16()
        expected = rotate(norm, angle.cos(), angle.sin())
        self.assertTrue(torch.equal(_rotate(x, positions, w), expected))


    def test_topk_shards(self):
        # Include ties at the cutoff, across shards and between signed zeros.
        logits = torch.randn(15, V).bfloat16()
        logits[0].zero_()
        logits[0, ::2] = -0.
        logits[1, ::4096] = math.inf
        logits[2].fill_(-math.inf)
        logits[3, -16:] = torch.arange(16, 32)
        logits[4, -1] = 100.
        raw = logits.view(torch.int16).int() & 65535
        raw[logits == 0] = 0
        rank = torch.where(raw & 32768 != 0, raw ^ 65535, raw ^ 32768).long()
        shard = V // 16
        keys = (rank.view(15, 16, shard) << 16) | (65535 - torch.arange(shard))
        # Warp-local top 16 is sufficient because a worse entry already
        # has at least 16 strictly better keys in the same warp.
        padded = F.pad(keys, (0, 512 * 25 - shard))
        per_warp = padded.view(15, 16, 25, 16, 32).transpose(2, 3).flatten(3).topk(16).values
        winners = per_warp.flatten(2).topk(16).values.flatten(1)
        stage2 = (winners & 0xffff0000) | (65535 - torch.arange(256))
        items = stage2.topk(16).indices
        tokens = items // 16 * shard + (~winners.gather(1, items) & 65535)
        stable = logits.float().argsort(descending=True, stable=True)[:, :16]
        self.assertTrue(torch.equal(stable, tokens))
        self.assertTrue(torch.equal(logits.gather(1, tokens).float(), logits.float().topk(16).values))
        self.assertTrue(torch.equal(tokens[3], logits[3].float().topk(16).indices))

    def test_lattice_and_masks(self):
        reference = _reference("test_lattice_tree.py", "build_best_first_tree")
        count = 0
        max_score_error = 0.
        order = torch.tensor([[32*j + 8*lane + 4*word + 2*pair + i
                               for pair in range(2) for lane in range(4) for i in range(2)]
                              for j in range(8) for word in range(2)])
        for _ in range(3):
            anchor = 30000
            ids = (torch.randperm(240).view(15, 16) + 500).tolist()
            a = torch.randn(15, 16, 256).bfloat16().float()
            a[0] = a[0, 0].clone()
            b = torch.randn(15, 16, 256).bfloat16().float()
            gate = torch.randn(15, 1, 256).bfloat16().float()
            unary = torch.randn(15, 1, 16).bfloat16().float()
            scores = unary + torch.einsum("epr,ecr->epc", a * gate, b)
            gated = a * gate
            hi = gated.bfloat16().float()
            low = (gated - hi).bfloat16().float()
            self.assertTrue(torch.equal(hi + low, gated))
            modeled = torch.zeros_like(scores)
            for channels in order:
                right = b[:, :, channels].transpose(1, 2)
                modeled += hi[:, :, channels] @ right
                modeled += low[:, :, channels] @ right
            modeled += unary
            max_score_error = max(max_score_error, (scores - modeled).abs().max().item())
            for budget in range(1, 17):
                for tau, branch in ((2., 8), (2., 4), (1., 1), (5., 16)):
                    args = anchor, ids, scores, budget, tau, branch
                    expected = reference(*args)
                    toks, parents, depths, masks = _cached_frontier(anchor, ids, modeled, budget, tau, branch)
                    self.assertEqual((toks, parents, depths), expected)
                    self.assertEqual((masks, depths), tree_layout(parents))
                    if branch == 1:
                        self.assertEqual((masks, depths), linear_layout(budget))
                        prev, path = 0, [anchor]
                        for e in range(budget - 1):
                            prev = int(scores[e, prev].argmax())
                            path.append(ids[e][prev])
                        self.assertEqual(path, toks)
                    count += 1
        self.assertEqual(df._policy(16, 2., 8, False), (16, 2., 8, False))
        for args in ((0, 2, 8), (17, 2, 8), (8, 0., 8), (8, float("nan"), 8), (16, 2., 17)):
            with self.assertRaises(ValueError):
                df._policy(*args, False)
        REPORT["lattice_reference_cases"] = count
        self.assertLess(max_score_error, 1.e-4)
        REPORT["cpu_selector_max_abs"] = max_score_error

    def test_prefill_chunks(self):
        draft = object.__new__(DFlash2Engine)
        draft.buf = b = df._Scratch("cpu")
        draft.ctx_len_gpu, draft.inject_pos_gpu, draft.acc_len_gpu = b.context, b.start, b.count
        draft.device = torch.device("cpu")
        calls = []
        draft._inject = lambda flat, start: calls.append((tuple(flat.shape), start))
        # Use a broadcast view to exercise non-contiguous tails and bounded copies.
        for pos, length in ((0, 17), (2041, 513), (522240, 2048), (500001, 2101)):
            calls.clear()
            b.count.fill_(7)
            taps = torch.zeros(1, 5, D, dtype=BF).expand(length, -1, -1)
            draft.inject_prefill_taps(taps, pos)
            self.assertEqual(sum(shape[0] for shape, _ in calls), min(length, W))
            self.assertEqual(calls[0][1], pos + max(0, length - W))
            self.assertTrue(all(0 < s[0] <= 256 and s[1] == 5 * D for s, _ in calls))
            self.assertEqual((int(b.context), int(b.start), int(b.count)), (pos + length, pos + length, 0))

    def test_launch_schedule(self):
        # Trace the actual launch function with host tensors. This checks all
        # cross-phase aliases and layer order without constructing a CUDA graph.
        draft = object.__new__(DFlash2Engine)
        b = draft.buf = df._Scratch("cpu")
        q = lambda label: df.Q4(label, None, None)
        draft.emb_packed, draft.emb_scale, draft.emb_offset = "embedded", None, None
        draft._head, draft.fc = q("head"), q("fc")
        draft._banks = tuple((f"k{i}", f"v{i}") for i in range(5))
        draft.layers = tuple(df.Layer(f"input{i}", f"post{i}", "qw", "kw", q(f"qkv{i}"),
                                      q(f"kv{i}"), q(f"o{i}"), q(f"gu{i}"), q(f"down{i}"),
                                      "ba", "wa", "bm", "wm") for i in range(5))
        draft.weights = df.Weights(draft.fc, "hidden", "final", "sel", "prev", "next", draft.layers)
        with patch.object(df, "cuda") as kernels:
            draft._launch((16, 2., 8, False))
            calls = kernels.w4a16_q4_gemm_b1.call_args_list
            labels = [c.args[1] for c in calls]
            self.assertEqual(labels, ["fc"] + [f"kv{i}" for i in range(5)] +
                             [f"{name}{i}" for i in range(5) for name in ("qkv", "o", "gu", "down")] + ["head"])
            self.assertEqual(calls[0].args[0].shape, (16, 5 * D))
            self.assertIs(calls[-1].args[0], b.slots_h)
            self.assertIs(calls[-1].args[-1], b.logits)
            self.assertEqual(kernels.bf16_projection.call_count, 11)
            self.assertEqual(kernels.inject_kv_scatter.call_count, 5)
            self.assertEqual(kernels.dflash2_swa_bidir_attn.call_count, 5)
            self.assertEqual(kernels.grouped_conv_finish_add_norm.call_count, 10)
            self.assertEqual(kernels.grouped_conv_finish_add_norm.call_args.args[4], "final")
            self.assertEqual(kernels.topk16_vocab.call_count, 1)
            self.assertEqual(kernels.selector_lattice_tree.call_args.args[-4:], (16, 2., 8, False))
            REPORT["draft_extension_calls"] = len(kernels.mock_calls)

    def test_decoder_commit(self):
        # Verify the real decoder's readback, pending-token and truncation logic
        # with non-linear accepted slots. Stand-ins never invoke a CUDA API.
        b = df._Scratch("cpu")
        b.masks[0] = 1
        b.parents[:5] = torch.tensor([-1, 0, 0, 2, 3])
        spec = SimpleNamespace()
        history, writes = [], []

        def commit(slots):
            history.append(slots)
            spec.position += len(slots)

        def propose():
            self.assertEqual(spec.position, int(b.context))
            writes.append((int(b.start), int(b.count)))
            token = int(b.anchor)
            b.tokens[:5] = torch.tensor([token, 12345, token + 1, token + 2, 555])

        def verify(tokens, masks, depths):
            token = int(tokens[0])
            self.assertEqual(token, int(b.anchor))
            preds = torch.tensor([token + 1, 111, token + 2, token + 3, 222])
            return preds, torch.arange(5)

        def match(preds, taps, budget):
            pos, cur, path = int(b.context), 0, []
            while True:
                path.append(cur)
                child = next((i for i in range(1, budget) if b.parents[i] == cur and
                              b.tokens[i] == preds[cur]), None)
                if child is None:
                    break
                cur = child
            n = len(path)
            b.count.fill_(n)
            b.slots[:n] = torch.tensor(path)
            b.emitted[:n] = preds[path]
            b.anchor.copy_(preds[cur])
            b.start.fill_(pos)
            b.context.add_(n)
            b.taps[:n, 0, 0] = taps[path].bfloat16()
            return b.packet

        spec.verify_step, spec.commit_tree = verify, commit
        draft = SimpleNamespace(buf=b, inject_and_draft=propose, match_and_gather_taps=match)
        dec = object.__new__(DFlash2SpeculativeDecoder)
        dec.spec_engine, dec.draft_engine, dec.policy = spec, draft, (5, 2., 8, False)
        dec._host = torch.empty_like(b.packet)
        dec._slots = dec._host[16:24].view(df.INT).numpy()
        dec._emitted, dec._count = dec._host[:16].numpy(), dec._host[24:].view(df.INT).numpy()
        dec._verify_inputs = (b.tokens[:12], b.masks[:12], b.depths[:12])
        dec._root_inputs = (b.anchor, b.masks[:1], b.depths[:1])
        for start, capacity, limit, eos, expected, reason in (
                (2047, 8192, 9, set(), 9, "length"), (4096, 8192, 30, {45}, 6, "eos"),
                (0, 100, 10, {40}, 1, "eos"), (524286, 524288, 20, set(), 3, "capacity"),
                (df.MAX_POSITION - 2, df.MAX_POSITION, 4, set(), 3, "capacity")):
            spec.position, spec.max_seq_len = start, capacity
            b.context.fill_(start)
            b.start.fill_(start)
            b.count.zero_()
            history.clear()
            writes.clear()
            out, cycles, end = dec._decode(40, limit, eos)
            self.assertEqual(out, list(range(40, 40 + expected)))
            self.assertEqual(end, reason)
            self.assertEqual(spec.position, start + expected - 1)
            self.assertEqual(int(b.context), spec.position)
            self.assertEqual(int(b.anchor), out[-1])
            self.assertEqual(cycles, len(history))
            self.assertTrue(all(path == [0, 2, 3][:len(path)] for path in history))
            if writes:
                self.assertEqual(writes[0], (start, 0))
                self.assertEqual(writes[1:], [(start + j * 3, 3) for j in range(len(writes) - 1)])


if __name__ == "__main__":
    torch.set_num_threads(min(6, torch.get_num_threads()))
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Offline))
    if not result.wasSuccessful() or torch.cuda.is_initialized():
        raise SystemExit(1)
    REPORT.update(tests=result.testsRun, torch_cuda_initialized=torch.cuda.is_initialized(),
                  python=sys.executable, torch=str(torch.__version__),
                  engine_sha256=hashlib.sha256((HERE / "dflash2_engine.py").read_bytes()).hexdigest())
    (HERE / "cpu_validation.json").write_text(json.dumps(REPORT, indent=2) + "\n", encoding="utf-8")
    print(f"CPU only, CUDA initialized = {torch.cuda.is_initialized()}. "
          f"Draft tensors = {REPORT['persistent_bytes']:,} bytes ({REPORT['persistent_gib']:.6f} GiB).")

