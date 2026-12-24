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
import random
import sys
import time
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

HERE = Path(__file__).resolve().parent
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parent))

import torch
import torch.nn.functional as F
from safetensors import safe_open

from dflash2_muse import DFlash2Engine, DFlash2SpeculativeDecoder, FastSuffixMatcher, build_ext
from dflash2_muse import dflash2_engine as df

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


def _tree_layout(parents):
    """Independent verifier contract. Walk each path all the way back to the root."""
    masks, depths = [], []
    for row, parent in enumerate(parents):
        bits = 1 << row
        while parent >= 0:
            assert parent < row and not bits & (1 << parent)
            bits |= 1 << parent
            parent = parents[parent]
        masks.append(bits)
        depths.append(bits.bit_count() - 1)
    return masks, depths


def _cpu_decoder(budget, dtype=df.INT, widths=df.NATIVE_M, **options):
    target = object()
    spec = SimpleNamespace(engine=target, taps=df.TAPS, supported_m=widths, save_logits=False,
                           device=torch.device("cpu"), _mask=torch.empty(max(widths), dtype=dtype),
                           capture_graphs=Mock())
    draft = SimpleNamespace(target=target, buf=df._Scratch("cpu", 16), capture_graph=Mock())
    return DFlash2SpeculativeDecoder(target, budget=budget, spec_engine=spec, draft_engine=draft, **options)


def _match_packet(b, preds, taps, budget, max_emit=df.PATH):
    """Host model of the path walk, with either full tap vectors or row labels."""
    cur, path = 0, []
    while len(path) < min(budget, max_emit, df.PATH):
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
    b.anchor.copy_(preds[path[-1]])
    b.start.copy_(b.context)
    b.context.add_(n)
    if taps.ndim == 3:
        b.taps[:n].copy_(taps[path])
    else:
        b.taps[:n, 0, 0] = taps[path].bfloat16()
    return b.packet


def _clip_count(stop, start, emitted):
    count = int(stop[2])
    eos = stop[3:3 + count].tolist() if count >= 0 else None
    take = min(len(emitted), int(stop[1]) - start)
    for i, token in enumerate(emitted[:take]):
        if (token in eos if eos is not None else (int(stop[3 + (token >> 5)]) >> (token & 31)) & 1):
            take = i + 1
            break
    stop[0] = take
    return take


def _mean_gap(values, adaptive=False):
    """Model the FP32 half-warp reduction, including the zero in lane 15."""
    gaps = torch.zeros(16)
    gaps[:15] = values[:, 0] - values[:, 1]
    for stride in (8, 4, 2, 1):
        gaps = gaps + gaps[torch.arange(16) ^ stride]
    return gaps[0] * (1. / 15) if adaptive else gaps[0] / 15


def _tip_query(b, budget, tip_min_depth=15, tip_max_candidates=1, *, adaptive=False):
    """CPU model of the leaf ballots and per-ancestor stores. Unused IDs stay stale."""
    words = b.tip_query.view(df.INT)
    spines = words[:32 * tip_max_candidates].view(df.LONG).view(-1, 16)
    meta = words[32 * tip_max_candidates:]
    used = set(b.parents[:budget].tolist())
    depths = b.depths[:budget].tolist()
    leaves = {j for j, depth in enumerate(depths) if depth >= tip_min_depth and j not in used}
    for i in range(tip_max_candidates):
        dep = max((depths[j] for j in leaves), default=0)
        hits = sum(1 << j for j in leaves if depths[j] == dep)
        node = (hits & -hits).bit_length() - 1
        if node >= 0:
            leaves.remove(node)
            bits = int(b.masks_i32[node]) & 0xffffffff
            for lane in range(budget):
                if bits >> lane & 1:
                    spines[i, depths[lane]] = b.tokens[lane]
        meta[2 * i] = node
        if (tip_min_depth, tip_max_candidates) != (15, 1):
            meta[2 * i + 1] = dep
    meta.view(torch.float32)[-1] = _mean_gap(b.values, adaptive)


def _tip_patch(b, node, budget):
    """Model the in-place warp stores. The oracle walks parents independently."""
    if not 12 <= node < budget - 1:
        return
    base = int(b.depths[node])
    length = min(int(b.tip_len_gpu), len(b.tip_tokens), 31 - base, budget - 1 - node)
    if length <= 0 or not 12 <= base <= 15:
        return
    keep = budget - length
    if ((b.parents[:keep] == node) & (b.tokens[:keep] == b.tip_tokens[0])).any():
        return
    anc = int(b.masks_i32[node]) & 0xffffffff
    for lane in range(keep, budget):
        off = lane - keep
        b.tokens[lane] = b.tip_tokens[off]
        b.parents[lane] = node if not off else lane - 1
        b.depths[lane] = base + 1 + off
        mask = anc | ((0xffffffff << keep) & (0xffffffff >> (31 - lane)))
        b.masks_i32[lane] = mask if lane < 31 else mask - (1 << 32)


def _suffix_reference(hist, extra, limit, lo, hi):
    tokens = hist + extra
    for n in range(hi, lo - 1, -1):
        for end in range(len(tokens) - 1, n - 1, -1):
            if tokens[end - n:end] == tokens[-n:]:
                return tokens[end:end + limit]
    return []


def _ring_search(ring, written, spine, limit):
    """Independent model of the 256 lanes, their warp maxima and the final reduction."""
    size = min(written, len(ring))
    def get(pos):
        if pos < size:
            return ring[(written - size + pos) % len(ring)]
        return spine[pos - size + 1]

    total = size + len(spine) - 1
    lanes = [0] * 256
    for t in range(256):
        for pos in range(t, total - 1, 256):
            if get(pos) != spine[-1]:
                continue
            n = 1
            while n < 6 and n <= pos and get(pos - n) == spine[-1 - n]:
                n += 1
            if n >= 3:
                lanes[t] = max(lanes[t], n << 16 | pos)
    best = max(max(lanes[w:w + 32]) for w in range(0, 256, 32))
    if not best:
        return 0, []
    n, end = divmod(best, 1 << 16)
    suffix = [get(p) for p in range(end + 1, min(total, end + 1 + limit))]
    return n << 32 | end, suffix


def _gpu_tip31_model(b, budget, length, gap, minimum, count, last_pos, **options):
    """Use the extension's host/device window search and model the warp stores."""
    b.tip_hit.zero_()
    words = b.tip_query.view(df.INT)
    meta = words[32 * count:]
    mean = float(meta.view(torch.float32)[-1])
    written = int(b.hist_len)
    if int(b.context) > last_pos or not written:
        return None
    spines = words[:32 * count].view(df.LONG).view(count, 16)
    choices = []
    if mean >= gap:
        for i in range(count):
            node = int(meta[2 * i])
            depth = 15 if len(meta) == 2 else int(meta[2 * i + 1])
            if minimum <= depth <= 15 and depth <= node < budget - 1:
                choices.append((node, spines[i, :depth + 1].tolist(), i + 1))
    if options.get("tip_root_fallback") and mean < options["tip_root_gap"]:
        choices.append((0, [int(b.anchor)], -1))
    reserve = options.get("tip_protect_slots", 0) if mean < options.get("tip_full_gap", 8.5) else 0
    min_n = options.get("tip_min_match", 3)
    if mean < options.get("tip_high_gap", 5.):
        min_n = max(min_n, options.get("tip_min_match_low_gap", 3))
    ring = b.hist_tokens.tolist()
    for node, spine, hit in choices:
        depth = len(spine) - 1
        assert spine[-1] == int(b.tokens[node]) and spine[0] == int(b.anchor)
        avail = min(length if node else 6, 31 - depth, budget - 1 - node, budget - reserve)
        score = df.cuda._tip31_score_cpu(ring, written, spine, min_n if node else 4)
        if not score:
            continue
        retained = min(written, len(ring))
        start = written - retained
        seq = [ring[p % len(ring)] for p in range(start, written)] + spine[1:]
        first = (score & 0xffff) + 1
        suffix = seq[first:first + avail]
        keep = budget - len(suffix)
        if not node:
            while suffix:
                child = next((j for j in range(keep) if int(b.parents[j]) == node
                              and int(b.tokens[j]) == suffix[0]), None)
                if child is None:
                    break
                node, depth, keep = child, depth + 1, keep + 1
                suffix.pop(0)
            if not suffix:
                return None
        assert node < keep
        bits = int(b.masks_i32[node])
        for lane, token in enumerate(suffix, keep):
            bits |= 1 << lane
            b.tokens[lane] = token
            b.parents[lane] = node if lane == keep else lane - 1
            b.depths[lane] = depth + 1 + lane - keep
            b.masks_i32[lane] = bits if lane < 31 else bits - (1 << 32)
        b.tip_hit.fill_(hit)
        return node, suffix
    return None


def _cached_frontier(anchor, ids, scores, budget, tau, branch, graft=(), max_graft=0):
    # Independent CPU model of the one-cached-candidate-per-parent device recurrence.
    probs = F.log_softmax(scores / tau, dim=-1).tolist()
    tokens, parents, depths, slots, path = [anchor], [-1], [0], [0], [0.]
    used, frontier, masks = [set()], {}, [1]
    suffix = list(graft[:min(max_graft, 8, 15)]) if budget >= 20 else []
    last = matched = tail = 0
    cap = min(16, budget) if branch == 1 else budget
    while len(tokens) < min(cap, budget - len(suffix) + matched):
        n = len(tokens)
        for parent in {last, n - 1}:
            if depths[parent] >= 15 or len(used[parent]) == branch:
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
        # Track overlaps incrementally, independently of the kernel's batched scan.
        if matched < len(suffix) and last == tail and tokens[n] == suffix[matched]:
            matched += 1
            tail = n
    for token in suffix[matched:]:
        n = len(tokens)
        tokens.append(token)
        parents.append(tail)
        depths.append(depths[tail] + 1)
        masks.append(masks[tail] | (1 << n))
        tail = n
    for i in range(len(tokens), budget):
        tokens.append(0)
        parents.append(-1)
        depths.append(0)
        masks.append(1 << i)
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
        # Module-based unittest runs start at the workspace root, unlike direct script runs.
        with patch.object(sys, "path", [str(HERE), *sys.path]):
            import dflash2_cuda as standalone
        self.assertEqual(standalone.STOP_WORDS, 3 + (V + 31) // 32)
        self.assertEqual(standalone._SuffixIndex([0] * 5).match(1), [0])
        self.assertEqual(Path(standalone.__file__).resolve(), Path(df.cuda.__file__).resolve())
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
        self.assertEqual(receipt["max_registers"], max(receipt["registers"].values()))
        self.assertEqual(receipt["compiler_warnings"] + receipt["compiler_errors"], 0)
        for name, item in receipt["sass"].items():
            self.assertLessEqual(item["registers"], 64)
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
        graft, = (v for k, v in receipt["sass"].items() if "apply_tip_graft_kernel" in k)
        self.assertLessEqual(graft["registers"], 32)
        self.assertEqual(graft["shared_bytes"], 0)
        gpu_tip, = (v for k, v in receipt["sass"].items() if "gpu_tip31_graft_kernel" in k)
        self.assertLessEqual(gpu_tip["registers"], 48)
        self.assertEqual(gpu_tip["shared_bytes"], (16 + 8) * 4)
        self.assertGreaterEqual(gpu_tip["vector_loads"], 1)
        prep, = (v for k, v in receipt["sass"].items() if "grouped_conv_prepare_kernel" in k)
        self.assertGreaterEqual(prep["vector_loads"], 4)
        self.assertGreaterEqual(prep["vector_stores"], 1)
        shards, = (v for k, v in receipt["sass"].items() if "topk_shards_kernelILi25E" in k)
        self.assertGreaterEqual(shards["streaming_loads"], 3)
        # CPU rejection must happen before any device guard or stream lookup.
        host = torch.zeros(1)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.w4a16_q4_gemm(host, host, host, host, host)
        for args in ({}, dict(vocab_size=16, hot_vocab_ids_opt=host)):
            with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
                df.cuda.topk16_vocab(host, host, host, host, **args)
        for args in ({}, dict(budget=32, graft_tokens=host, graft_len_gpu=host, max_graft=8)):
            with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
                df.cuda.selector_lattice_tree(*([host] * 10), **args)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.match_and_gather_taps(*([host] * 11), budget=32)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.selector_lattice_tree(*([host] * 10), budget=32, tip_query=host)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.selector_lattice_tree(*([host] * 10), budget=32, tip_query=host,
                                          tau_high_conf=1.25, gap_lo=2.5, gap_hi=5.,
                                          tip_min_depth=12, tip_max_candidates=2)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.apply_tip_graft(*([host] * 6), 15, 32)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.match_and_gather_taps(*([host] * 11), budget=32, max_emit=32)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.match_and_gather_taps(*([host] * 11), budget=32, max_emit=32,
                                         hist_tokens=host, hist_len=host)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.gpu_tip31_graft(*([host] * 7), budget=32, tip_max_candidates=2,
                                    ctx_len_gpu=host, last_tip_pos=256, tip_hit=host)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.gpu_tip31_graft(*([host] * 7), budget=32, tip_max_candidates=4,
                                    tip_min_match=3, tip_min_match_low_gap=4, tip_high_gap=5.,
                                    tip_protect_slots=22, tip_full_gap=8.5,
                                    tip_root_fallback=True, tip_root_gap=4.5)
        with self.assertRaisesRegex(RuntimeError, "expects CUDA"):
            df.cuda.match_and_gather_taps(*([host] * 11), stop=host)

    def test_checkpoint_and_memory(self):
        self.assertEqual(df.TAPS, (0, 12, 24, 36, 48))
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
        self.assertEqual((df.BLOCK, df.STEPS, df.NODES, df.PATH), (16, 15, 32, 32))
        self.assertEqual((b.packet.numel(), b.packet.nbytes), (49, 392))
        self.assertEqual(b.taps.shape, (32, 5, D))
        self.assertEqual((b.slots.numel(), b.emitted.numel(), b.count.numel()), (32, 32, 1))
        self.assertEqual([t.data_ptr() - b.packet.data_ptr() for t in (b.emitted, b.slots, b.count)],
                         [0, 256, 384])
        self.assertIsNone(b.tip_query)
        self.assertIsNone(b.tip_reply)
        for field in (b.tokens, b.masks_i32, b.depths, b.parents):
            self.assertEqual(tuple(field.shape), (32,))
        self.assertEqual(b.masks_i32.dtype, torch.int32)
        self.assertIsNone(b.graft_packet)
        for group in ((b.x, b.conv, b.dyn, b.qkv, b.attn, b.partial, b.h),
                      (b.x, b.conv, b.dyn, b.gu, b.act, b.h), (b.prefill_h, b.prefill_kv),
                      (b.logits, b.gate, b.topk, b.cand_ids, b.values, b.slots_h)):
            intervals = sorted((x.data_ptr(), x.data_ptr() + x.nbytes) for x in group)
            self.assertTrue(all(a[1] <= z[0] for a, z in zip(intervals, intervals[1:])))
            self.assertTrue(all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in group))
        REPORT.update(tensors=len(layout), packed_matrices=len(names), checkpoint_bytes=payload,
                      weights_bytes=weights, ring_bytes=ring, scratch_bytes=scratch,
                      persistent_bytes=total, persistent_gib=total / df.GIB)
        draft = object.__new__(DFlash2Engine)
        draft.buf, draft.weight_bytes, draft.kv_bytes = b, weights, ring
        draft.hot_head = draft.hot_vocab_ids = None
        self.assertEqual(draft.persistent_bytes, total)
        REPORT["hot_vocab_memory"] = {}
        # Expanded rows keep the source small. The actual packed slices and
        # mapping are materialized on CPU, with the same shapes as the device.
        row = torch.arange(V)[:, None]
        head = df.Q4(row.byte().expand(V, D // 2), (row % 1024).half().expand(V, 26),
                     (row % 127).half().expand(V, 26))
        self.assertIs(df._draft_head(head, None)[0], head)
        for size in (16, 32768, 65536):
            source_ids = torch.arange(V - 1, -1, -1)[:2 * size:2]
            draft.hot_head, draft.hot_vocab_ids = df._draft_head(head, source_ids)
            self.assertTrue(draft.hot_vocab_ids.is_contiguous())
            self.assertNotEqual(draft.hot_vocab_ids.data_ptr(), source_ids.data_ptr())
            for original, compact in zip(head, draft.hot_head):
                self.assertTrue(compact.is_contiguous())
                self.assertTrue(torch.equal(compact[:, 0], original[source_ids, 0]))
                self.assertTrue(torch.equal(compact[:, -1], original[source_ids, -1]))
            source_ids[0] = 0
            self.assertEqual(int(draft.hot_vocab_ids[0]), V - 1)
            draft.buf = small = df._Scratch("cpu", size)
            self.assertEqual(small.logits.shape, (15, size))
            self.assertTrue(small.logits.is_contiguous())
            self.assertEqual(small.partial.numel(), df.cuda.ATTN_PARTIAL_FLOATS)
            self.assertEqual(small.prefill_kv.shape, (256, 2048))
            packed = size * (D // 2 + 4 * (D // 256))
            self.assertEqual(draft.hot_head_bytes, packed)
            self.assertEqual(draft.hot_vocab_bytes, packed + size * 8)
            expected = weights + ring + small.nbytes + packed + size * 8
            self.assertEqual(draft.persistent_bytes, expected)
            small.enable_graft()
            tokens_ptr = small.graft_tokens.data_ptr()
            small.enable_graft()
            self.assertEqual(small.graft_tokens.data_ptr(), tokens_ptr)
            self.assertEqual(draft.persistent_bytes, expected + 68)
            REPORT["hot_vocab_memory"][size] = dict(packed_bytes=packed, id_bytes=size * 8,
                persistent_bytes=expected, persistent_with_graft_bytes=draft.persistent_bytes)
        for bad in (torch.arange(16).int(), torch.arange(16).view(1, -1), torch.arange(0),
                    torch.arange(17), torch.arange(16) - 1, torch.arange(16) + V - 15,
                    torch.zeros(16, dtype=torch.long), torch.arange(V + 16)):
            with self.assertRaises(ValueError):
                df._draft_head(head, bad)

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
                        (6656, (1, 15, 16, 32)), (19968, (16,)), (33280, (16, 32, 33))):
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


    def test_paired_conv_reduction_order(self):
        def reduce_lanes(x, start):
            while start:
                x = x + x[..., torch.arange(x.size(-1)) ^ start]
                start //= 2
            return x[..., 0]

        # Channel pairing must preserve the exact FP32 summation tree,
        # including the 13 successive per-lane squared additions.
        channels = torch.arange(13 * 64).view(-1, 1) * 8 + torch.arange(8)
        self.assertTrue(torch.equal(channels.flatten(), torch.arange(D)))
        self.assertTrue(torch.equal(channels // 16, (channels[:, :1] // 16).expand_as(channels)))
        data = (torch.randn(16, D) * torch.exp2(torch.randint(-9, 9, (16, D)).float())).bfloat16()
        ref = torch.zeros(16, 16, 32)
        pairs = torch.zeros(16, 16, 16, 2)
        for x in data.float().view(16, 13, 512).unbind(1):
            ref = torch.addcmul(ref, x.view_as(ref), x.view_as(ref))
            pairs = torch.addcmul(pairs, x.view_as(pairs), x.view_as(pairs))
        want = reduce_lanes(ref, 16)
        got = reduce_lanes(pairs[..., 0], 8) + reduce_lanes(pairs[..., 1], 8)
        self.assertTrue(torch.equal(want.view(df.INT), got.view(df.INT)))
        self.assertTrue(torch.equal(reduce_lanes(want, 8), reduce_lanes(got, 8)))
        # Four stripes x eight rows per warp use 32 distinct shared banks.
        for group in range(4):
            for row in (0, 8):
                banks = {((4 * group + (t & 3)) * 24 + row + t // 4) % 32 for t in range(32)}
                self.assertEqual(banks, set(range(32)))

    def test_topk_shards(self):
        widths = (16, 32, 240, 256, 272, 32768, 32784, 65536, 65552, 196608, 196624, V - 16, V)
        for vocab in widths:
            with self.subTest(vocab=vocab):
                self._check_topk(vocab)
        REPORT["topk_vocab_sizes"] = widths

    def _check_topk(self, vocab):
        # Include ties at the cutoff, across shards and between signed zeros.
        logits = torch.randn(15, vocab).bfloat16()
        logits[0].zero_()
        logits[0, ::2] = -0.
        logits[1, ::4096] = math.inf
        logits[2].fill_(-math.inf)
        logits[3, -16:] = torch.arange(16, 32)
        logits[4, -1] = 100.
        raw = logits.view(torch.int16).int() & 65535
        raw[logits == 0] = 0
        rank = torch.where(raw & 32768 != 0, raw ^ 65535, raw ^ 32768).long()
        shard = vocab // 16
        keys = (rank.view(15, 16, shard) << 16) | (65535 - torch.arange(shard))
        # Warp-local top 16 is sufficient because a worse entry already
        # has at least 16 strictly better keys in the same warp.
        items_per_lane = 4 if vocab <= 32768 else (8 if vocab <= 65536 else 25)
        if shard >= 24 * 512:
            # Mirror the aligned vector loads including every possible row
            # overlap, and account for the scalar remainder in the same warp.
            starts = torch.arange(16).view(16, 1) * shard
            skip = starts & 7
            local = torch.arange(24 * 512).view(3, 512, 8).transpose(1, 2).reshape(-1)
            local = torch.cat((local, torch.arange(24 * 512, 25 * 512))) - skip
            self.assertTrue(torch.all((starts + local[:, :24 * 512:4096]) % 8 == 0))
            valid = (local >= 0) & (local < shard)
            self.assertEqual(int(valid.sum()), 16 * shard)
            self.assertEqual(int((starts + local[:, :24 * 512]).min()), 0)
            self.assertLess(int((starts + local[:, :24 * 512]).max()), vocab)
            padded = keys.gather(2, local.clamp(0, shard - 1).expand(15, -1, -1))
            padded.masked_fill_(~valid, 0)
        else:
            padded = F.pad(keys, (0, 512 * items_per_lane - shard))
        per_warp = padded.view(15, 16, items_per_lane, 16, 32).transpose(2, 3).flatten(3).topk(16).values
        winners = per_warp.flatten(2).topk(16).values.flatten(1)
        stage2 = (winners & 0xffff0000) | (65535 - torch.arange(256))
        items = stage2.topk(16).indices
        tokens = items // 16 * shard + (~winners.gather(1, items) & 65535)
        stable = logits.float().argsort(descending=True, stable=True)[:, :16]
        self.assertTrue(torch.equal(stable, tokens))
        self.assertTrue(torch.equal(logits.gather(1, tokens).float(), logits.float().topk(16).values))
        self.assertTrue(torch.equal(tokens[3], logits[3].float().topk(16).indices))
        hot_ids = torch.randperm(V)[:vocab]
        self.assertTrue(torch.equal(hot_ids[tokens], hot_ids[stable]))
        self.assertTrue(torch.equal(hot_ids[tokens[0]], hot_ids[:16]))
        self.assertEqual(int(hot_ids[tokens[4, 0]]), int(hot_ids[-1]))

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
            for budget in range(1, 33):
                for tau, branch in ((2., 8), (2., 4), (1., 1), (5., 16)):
                    args = anchor, ids, scores, budget, tau, branch
                    expected = reference(*args)
                    toks, parents, depths, masks = _cached_frontier(anchor, ids, modeled, budget, tau, branch)
                    length = len(expected[0])
                    self.assertEqual((toks[:length], parents[:length], depths[:length]), expected)
                    self.assertEqual((masks, depths), _tree_layout(parents))
                    self.assertLessEqual(max(depths), 15)
                    self.assertEqual(len(toks), budget)
                    self.assertEqual(len({(p, t) for p, t in zip(parents[1:], toks[1:]) if p >= 0}),
                                     length - 1)
                    signed = torch.tensor(masks, dtype=torch.int64).int()
                    self.assertEqual((signed.long() & 0xffffffff).tolist(), masks)
                    if budget == 32:
                        self.assertLess(int(signed[31]), 0)
                    if budget <= 16:
                        self.assertEqual(signed.to(torch.uint16).tolist(), masks)
                    if branch == 1:
                        self.assertEqual(masks[:length], [(2 << j) - 1 for j in range(length)])
                        self.assertEqual(parents[length:], [-1] * (budget - length))
                        prev, path = 0, [anchor]
                        for e in range(length - 1):
                            prev = int(scores[e, prev].argmax())
                            path.append(ids[e][prev])
                        self.assertEqual(path, toks[:length])
                    else:
                        self.assertEqual(length, budget)
                    count += 1
        self.assertEqual(df._policy(16, 2., 8, False), (16, 2., 8, False))
        self.assertEqual(df._policy(32, 2., 8, False), (32, 2., 8, False))
        for args in ((0, 2, 8), (33, 2, 8), (8, 0., 8), (8, float("nan"), 8), (16, 2., 17)):
            with self.assertRaises(ValueError):
                df._policy(*args, False)
        REPORT["lattice_reference_cases"] = count
        self.assertLess(max_score_error, 1.e-4)
        REPORT["cpu_selector_max_abs"] = max_score_error

    def test_adaptive_tau(self):
        # Call the host build of the exact scalar policy used by the kernel.
        native = df.cuda._effective_tau
        values = torch.zeros(15, 16)
        cases = ((1., 2.), (2.5, 2.), (3.125, 1.8125), (3.75, 1.625),
                 (4.375, 1.4375), (5., 1.25), (9., 1.25))
        for gap, expected in cases:
            self.assertEqual(native(2., 1.25, 2.5, 5., gap), expected)
            values[:, 0] = gap
            values[0, 0] -= 1.
            values[-1, 0] += 1.  # the final slot must participate
            # FP32 multiplication by 1/15 can round one ULP above division.
            mean = _mean_gap(values, adaptive=True)
            self.assertEqual(float(_mean_gap(values)), gap)
            t = ((mean - 2.5) / 2.5).clamp(0., 1.)
            self.assertEqual(native(2., 1.25, 2.5, 5., float(mean)), float(2. - t * .75))
        for lo, hi in ((3., 3.), (5., 3.)):
            self.assertEqual(native(2., 1.25, lo, hi, 2.999), 2.)
            self.assertEqual(native(2., 1.25, lo, hi, hi), 1.25)
        # Omitted and nonpositive endpoints retain the exact FP32 denominator.
        scores = torch.randn(15, 16, 16)
        scores -= scores.amax(-1, keepdim=True)
        for disabled in (None, 0., -1.):
            opts = df._selector_options(disabled, 2.5, 5., 15, 1)
            self.assertEqual(opts, {})
            for tau in (1., 1.4, 2., 3.125):
                eff = native(tau, opts.get("tau_high_conf", 0.), 2.5, 5., 7.)
                self.assertEqual(eff, float(torch.tensor(tau)))
                self.assertTrue(torch.equal(F.log_softmax(scores / eff, -1).view(df.INT),
                                            F.log_softmax(scores / tau, -1).view(df.INT)))
        for bad in (dict(tau_high_conf=float("nan")), dict(tau_high_conf=1.e-60),
                    dict(gap_hi=float("inf")), dict(gap_lo=-1.e100),
                    dict(tip_min_depth=11), dict(tip_min_depth=16),
                    dict(tip_max_candidates=0), dict(tip_max_candidates=5),
                    dict(tip_min_depth=12, tip_max_len=20)):
            with self.assertRaises(ValueError):
                _cpu_decoder(32, use_tip_graft=True, **bad)
        REPORT["adaptive_tau_gap_and_temperature"] = cases

    def test_adaptive_graft(self):
        # Two long spines. Parent 16 and its descendants must win in the
        # upper half-warp after the first chain has exhausted all 15 edges.
        ids = (torch.arange(240).view(15, 16) + 1000).tolist()
        scores = torch.full((15, 16, 16), -100.)
        scores[:, :, 0] = 0.
        scores[0, :, 1] = -1.
        scores[1, 1, 0], scores[1, 1, 1] = -100., 0.
        first = [row[0] for row in ids[:8]]
        other = [ids[0][1], ids[1][1], *first[2:]]
        novel = list(range(30000, 30008))
        cases = 0
        for budget in (16, 19, 20, 24, 32):
            args = 42, ids, scores, budget, 1., 8
            pure = _cached_frontier(*args)
            self.assertEqual(max(pure[2]), 15)
            if budget >= 20:
                self.assertEqual(pure[1][16:19], [0, 16, 17])
            for graft, limit in (([], 8), (novel, 0), (novel, 8), (first, 8),
                                 (first[:3] + novel[:5], 8), (other, 7), (novel, 4),
                                 ([other[0], first[1], *novel[:4]], 6)):
                cases += 1
                got = _cached_frontier(*args, graft, limit)
                tokens, parents, depths, masks = got
                self.assertEqual((masks, depths), _tree_layout(parents))
                self.assertLessEqual(max(depths), 15)
                self.assertEqual(len(set(zip(parents, tokens))), budget)
                self.assertTrue(masks[-1] & (1 << (budget - 1)))
                suffix = graft[:limit] if budget >= 20 else []
                # Independent oracle: retain the longest pure prefix for which
                # the remaining suffix still fits. Count only same-parent hits.
                tail, overlap = 0, 0
                for i, token in enumerate(suffix):
                    hit = next((j for j in range(budget) if pure[0][j] == token
                                and pure[1][j] == tail), None)
                    if hit is None or hit + len(suffix) - i > budget:
                        break
                    tail, overlap = hit, i + 1
                keep = budget - len(suffix) + overlap
                for actual, base in zip(got, pure):
                    self.assertEqual(actual[:keep], base[:keep])
                self.assertEqual(tokens[keep:], suffix[overlap:])
                if keep < budget:
                    self.assertEqual(parents[keep:], [tail, *range(keep, budget - 1)])
                    self.assertEqual(depths[-1], len(suffix))
                if budget == 24 and graft == other:
                    self.assertEqual(got, pure)  # each hit exposes the next one
                if budget == 32 and suffix == novel:
                    self.assertEqual(masks[-1], 0xff000001)
                    self.assertEqual(parents[-1], 30)
        _, parents, depths, masks = _cached_frontier(42, ids, scores, 32, 1., 1, novel, 8)
        self.assertEqual(depths, list(range(16)) + list(range(1, 9)) + [0] * 8)
        self.assertEqual(parents[24:], [-1] * 8)
        self.assertEqual(masks[31], 1 << 31)
        REPORT["adaptive_graft_cases"] = cases

    def test_tip_query_and_graft(self):
        dec = _cpu_decoder(32, use_tip_graft=True)
        b = dec.draft_engine.buf
        addresses = (b.tip_query.data_ptr(), b.tip_reply.data_ptr())
        b.enable_tip()
        self.assertEqual(addresses, (b.tip_query.data_ptr(), b.tip_reply.data_ptr()))
        self.assertEqual((b.tip_query.nbytes, b.tip_reply.nbytes), (136, 68))
        self.assertEqual((dec._tip_host.nbytes, dec._tip_reply.nbytes), (136, 68))
        rng = random.Random(1531)
        trials = 0
        for budget in range(20, 33):
            for node in range(15, budget):
                # Include off-spine ancestors, a competing depth-15 leaf and
                # the case where the first depth-15 node has no slots left.
                path = [0, *sorted(rng.sample(range(1, node), 14)), node]
                parents = [-1] + [0] * 31
                for parent, child in zip(path, path[1:]):
                    parents[child] = parent
                if node + 1 < 32:
                    parents[node + 1] = path[-2]
                masks, depths = _tree_layout(parents)
                b.tokens.copy_(torch.arange(32) + 100000)
                b.parents.copy_(torch.tensor(parents))
                b.depths.copy_(torch.tensor(depths))
                b.masks_i32.copy_(torch.tensor(masks, dtype=df.LONG).int())
                b.values.copy_((torch.randint(-128, 128, (15, 16)) / 8.).sort(descending=True).values)
                _tip_query(b, budget)
                dec._tip_host.copy_(b.tip_query)
                self.assertEqual(int(dec._tip_node[0]), node)
                self.assertEqual(float(dec._tip_gap[0]), float((b.values[:, 0] - b.values[:, 1]).mean()))
                walk, cur = [], node
                while cur >= 0:
                    walk.append(int(b.tokens[cur]))
                    cur = parents[cur]
                self.assertEqual(dec._tip_host[:16].tolist(), walk[::-1])
                self.assertEqual(dec._tip_spine.tolist(), walk[-2::-1])
                fields = b.tokens, b.parents, b.depths, b.masks_i32
                original = tuple(x.clone() for x in fields)
                b.tip_tokens.copy_(torch.arange(16) + 170000)
                for requested in (*range(17), 21):
                    for t, old in zip(fields, original):
                        t.copy_(old)
                    b.tip_len_gpu.fill_(requested)
                    _tip_patch(b, node, budget)
                    length = min(16, requested, budget - node - 1)
                    keep = budget - length
                    for t, old in zip(fields, original):
                        self.assertTrue(torch.equal(t[:keep], old[:keep]))
                        self.assertTrue(torch.equal(t[budget:], old[budget:]))
                    got_parents = b.parents[:budget].tolist()
                    self.assertTrue(all(p < i for i, p in enumerate(got_parents)))
                    pairs = list(zip(got_parents, b.tokens[:budget].tolist()))
                    self.assertEqual(len(set(pairs)), budget)
                    masks, depths = _tree_layout(got_parents)
                    self.assertEqual((b.masks_i32[:budget].long() & 0xffffffff).tolist(), masks)
                    self.assertEqual(b.depths[:budget].tolist(), depths)
                    if length:
                        self.assertEqual(got_parents[keep:], [node, *range(keep, budget - 1)])
                        self.assertEqual(b.tokens[keep:budget].tolist(), b.tip_tokens[:length].tolist())
                        self.assertEqual(depths[keep:], list(range(16, 16 + length)))
                    if budget == 32:
                        self.assertLess(int(b.masks_i32[31]), 0)
                        if length == 16:
                            self.assertEqual((int(b.masks_i32[31]), depths[-1]), (-1, 31))
                    trials += 1
        # Out-of-budget hits and a stale spine must be ignored on a miss.
        b.depths.zero_()
        b.depths[25] = 15
        _tip_query(b, 24)
        self.assertEqual(int(b.tip_query.view(df.INT)[32]), -1)
        REPORT.update(tip_graft_cases=trials, tip_query_bytes=b.tip_query.nbytes,
                      tip_reply_bytes=b.tip_reply.nbytes)

    def test_multi_tip_leaves(self):
        # A common path through depth 11, followed by the listed branch edges.
        trunk = [-1, *range(11)]
        cases = (
            ([11, 12, 13, 14, 14, 14], [15, 16]),  # 3 equal tips, first two win
            ([11, 11, 13, 14, 15, 13, 17], [16, 18]),  # skip 15 (ancestor) and 12 (shallower)
            ([11, 11, 13, 14, 13], [15, 16]),  # no depth-15 leaf
            ([11, 11], [12, 13]),
            ([11, 12, 13, 14], [15]),  # a single linear path
            ([], []),
        )
        checked, packet_bytes = 0, {}
        for minimum, count in ((12, 2), (13, 2), (15, 2), (12, 1)):
            dec = _cpu_decoder(32, use_tip_graft=True, tip_min_depth=minimum, tip_max_candidates=count)
            b = dec.draft_engine.buf
            self.assertEqual(b.tip_query.nbytes, 136 * count + 4)
            packet_bytes[count] = b.tip_query.nbytes
            self.assertEqual(dec._tip_host.nbytes, b.tip_query.nbytes)
            self.assertEqual(b.tip_reply.nbytes, (32 - minimum) * 4)
            addresses = b.tip_query.data_ptr(), b.tip_reply.data_ptr()
            b.enable_tip()
            b.enable_tip(minimum, count)
            self.assertEqual(addresses, (b.tip_query.data_ptr(), b.tip_reply.data_ptr()))
            b.tokens.copy_(torch.arange(32) + 120000)
            b.values.zero_()
            b.values[:, 0] = 6.
            for extra, ranked in cases:
                parents = trunk + extra
                parents += [-1] * (32 - len(parents))
                parents[24] = 11  # outside the active tree
                masks, depths = _tree_layout(parents)
                b.parents.copy_(torch.tensor(parents))
                b.depths.copy_(torch.tensor(depths))
                b.masks_i32.copy_(torch.tensor(masks, dtype=df.LONG).int())
                b.tip_query.fill_(-1)
                _tip_query(b, 24, minimum, count, adaptive=True)
                dec._tip_host.copy_(b.tip_query)
                expected = [j for j in ranked if depths[j] >= minimum][:count]
                self.assertEqual(dec._tip_node.tolist(), expected + [-1] * (count - len(expected)))
                self.assertEqual(dec._tip_depth.tolist(), [depths[j] for j in expected] +
                                 [0] * (count - len(expected)))
                self.assertEqual(float(dec._tip_gap[0]), float(_mean_gap(b.values, adaptive=True)))
                for i, node in enumerate(expected):
                    self.assertNotIn(node, parents[:24])
                    cur, walk = node, []
                    while cur >= 0:
                        walk.append(int(b.tokens[cur]))
                        cur = parents[cur]
                    ids = dec._tip_host[:32 * count].view(df.LONG).view(count, 16)
                    self.assertEqual(ids[i, :len(walk)].tolist(), walk[::-1])
                    self.assertEqual(dec._tip_spines[i, :depths[node]].tolist(), walk[-2::-1])
                    if i:
                        self.assertFalse(masks[expected[0]] & (1 << node))
                checked += 1
        REPORT.update(multi_tip_query_cases=checked, multi_tip_query_bytes=packet_bytes[2],
                      single_fallback_query_bytes=packet_bytes[1])

    def test_multi_tip_lookup_order(self):
        dec = _cpu_decoder(32, use_tip_graft=True, tip_min_depth=12, tip_max_candidates=2)
        draft, b = dec.draft_engine, dec.draft_engine.buf
        draft.apply_tip_graft = Mock()
        b.values.zero_()
        b.values[:, 0] = 6.
        b.tokens.copy_(torch.arange(32) + 1000)
        # The secondary is an earlier lane and one level shallower. Poison the
        # unused spine slots so a stale token or a duplicate anchor fails lookup.
        for primary in (16, 31):
            parents = [-1, *range(14), 13] + [-1] * 16
            parents[primary] = 14
            masks, depths = _tree_layout(parents)
            b.parents.copy_(torch.tensor(parents))
            b.depths.copy_(torch.tensor(depths))
            b.masks_i32.copy_(torch.tensor(masks, dtype=df.LONG).int())
            b.tip_query.fill_(-1)
            _tip_query(b, 32, 12, 2)
            first = [*range(1001, 1015), 1000 + primary]
            second = [*range(1001, 1014), 1015]
            for hit in (0, 1, None):
                prompt = [*(first if hit == 0 else second if hit == 1 else []), 80000, 1000]
                matcher = Mock(wraps=FastSuffixMatcher(prompt))
                draft.apply_tip_graft.reset_mock()
                staged = dec._try_tip(matcher, 32)
                queries = matcher.match_after.call_args_list
                wanted = [] if primary == 31 else [first]
                if primary == 31 or hit != 0:
                    wanted.append(second)
                self.assertEqual([q.args[0] for q in queries], wanted)
                self.assertEqual([q.kwargs["max_len"] for q in queries],
                                 [15 if spine == first else 16 for spine in wanted])
                self.assertEqual(staged, hit == 1 or (hit == 0 and primary != 31))
                if staged:
                    # A continuation can cross from history into the speculative spine.
                    suffix = _suffix_reference(prompt, wanted[-1], 15 if hit == 0 else 16, 3, 6)
                    draft.apply_tip_graft.assert_called_once_with(primary if hit == 0 else 15, len(suffix))
                    self.assertEqual(b.tip_tokens[:int(b.tip_len_gpu)].tolist(), suffix)
                else:
                    draft.apply_tip_graft.assert_not_called()

    def test_generalized_tip_graft(self):
        b = df._Scratch("cpu", 16)
        b.enable_tip(12, 2)
        b.tip_tokens.copy_(torch.arange(19) + 170000)
        fields = b.tokens, b.parents, b.depths, b.masks_i32
        trials = 0
        for base in range(12, 16):
            for node in (base, base + 3, 21, 30, 31):
                parents = [-1, *range(base - 1)] + [0] * (32 - base)
                parents[node] = base - 1
                masks, depths = _tree_layout(parents)
                original = (torch.arange(32) + 110000, torch.tensor(parents, dtype=df.INT),
                            torch.tensor(depths, dtype=df.INT), torch.tensor(masks, dtype=df.LONG).int())
                for requested in (-1, 0, 1, 6, 16, 17, 18, 19, 25):
                    for t, old in zip(fields, original):
                        t.copy_(old)
                    b.tip_len_gpu.fill_(requested)
                    _tip_patch(b, node, 32)
                    length = max(0, min(requested, 31 - base, 31 - node))
                    keep = 32 - length
                    for t, old in zip(fields, original):
                        self.assertTrue(torch.equal(t[:keep], old[:keep]))
                    got = b.parents.tolist()
                    self.assertEqual(got[keep:], ([node, *range(keep, 31)] if length else []))
                    self.assertEqual(b.tokens[keep:].tolist(), b.tip_tokens[:length].tolist())
                    self.assertEqual(len(set(zip(got, b.tokens.tolist()))), 32)
                    layout = _tree_layout(got)
                    self.assertEqual(((b.masks_i32.long() & 0xffffffff).tolist(), b.depths.tolist()), layout)
                    self.assertLess(int(b.masks_i32[31]), 0)
                    self.assertEqual(max(layout[1]), base + length)
                    self.assertLessEqual(max(layout[1]), 31)
                    if base + length == 31:
                        self.assertEqual(int(b.masks_i32[31]), -1)
                    trials += 1
            # Bypass the selector with a retained child matching the first reply ID.
            if base < 15:
                b.parents.copy_(torch.tensor([-1, *range(base + 1)] + [0] * (30 - base)))
                masks, depths = _tree_layout(b.parents.tolist())
                b.depths.copy_(torch.tensor(depths))
                b.masks_i32.copy_(torch.tensor(masks, dtype=df.LONG).int())
                b.tokens[base + 1] = b.tip_tokens[0]
                b.tip_len_gpu.fill_(2)
                before = tuple(t.clone() for t in fields)
                _tip_patch(b, base, 32)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(before, fields)))
        REPORT.update(deep_leaf_graft_cases=trials, duplicate_guards=3)

    def test_suffix_matcher(self):
        # Prefer the six-token context to a newer five- or four-token match.
        prefix = [0, 1, 2, 3, 4, 5, 70, 71, 72, 73, 74, 75, 76, 77,
                  9, 1, 2, 3, 4, 5, 80, 81, 8, 7, 2, 3, 4, 5, 90, 91]
        matcher = FastSuffixMatcher(torch.tensor([prefix]), 8)
        self.assertEqual(matcher.match(), [])
        matcher.extend([0, 1, 2, 3, 4, 5])
        self.assertEqual(matcher.match(), list(range(70, 78)))
        matcher.extend([99, 6, 1, 2, 3, 4, 5])
        self.assertEqual(matcher.match()[0], 99)
        self.assertEqual(FastSuffixMatcher(prefix + [6, 1, 2, 3, 4, 5], 2).match(), [80, 81])
        self.assertEqual(FastSuffixMatcher(prefix + [6, 0, 2, 3, 4, 5], 2).match(), [90, 91])
        self.assertEqual(FastSuffixMatcher(prefix + [3, 4, 5]).match(), [])
        self.assertEqual(FastSuffixMatcher([0] * 7).match(), [0])
        self.assertEqual(FastSuffixMatcher([0] * 7, 0).match(), [])
        for limit in (-1, 9):
            with self.assertRaises(ValueError):
                FastSuffixMatcher([], limit)
        for invalid in (-1, V):
            with self.assertRaisesRegex(RuntimeError, "outside vocabulary"):
                matcher.extend([invalid])
        # Cross a table resize and force collisions, repeated zeros and short
        # histories. Compare each query to an exact tuple-key dictionary.
        ref, history, rng = {}, [], random.Random(8916)
        matcher = FastSuffixMatcher(max_graft=8)
        for _ in range(1800):
            chunk = rng.choices([0, 1, 2, 3, 4, V - 1, 10023], k=rng.randint(1, 16))
            matcher.extend(chunk)
            for token in chunk:
                for n in (4, 5, 6):
                    if len(history) >= n:
                        ref[tuple(history[-n:])] = len(history)
                history.append(token)
            for n in (6, 5, 4):
                pos = ref.get(tuple(history[-n:]))
                if pos:
                    break
            self.assertEqual(matcher.match(), history[pos:pos + 8] if pos else [])

    def test_suffix_match_after(self):
        # Match inside extra, across the join, at the live history suffix,
        # with overlapping keys, and with a continuation crossing the join.
        cases = [
            ([], [1, 2, 3, 7, 1, 2, 3]),
            ([7, 1, 2], [3, 8, 1, 2, 3]),
            ([0, 1, 2, 3], [99, 1, 2, 3]),
            ([1, 2, 3, 9], [1, 2, 3]),
            ([0] * 7, [0] * 15),
            ([1, 2, 3, 4, 5, 6, 70, 71], [9, 2, 3, 4, 5, 6, 80, 1, 2, 3, 4, 5, 6]),
            ([1, 2, 3, 9, 1, 2, 3, 8], [1, 2, 3, 7, 1, 2, 3]),
            (list(range(16)) + [0, 1, 2, 3, 4, 5], []),
        ]
        rng = random.Random(3189)
        for _ in range(160):
            vocab = [0, 1, 2, 3, V - 1]
            cases.append((rng.choices(vocab, k=rng.randrange(100)),
                          rng.choices(vocab, k=rng.randrange(24))))
        queries = 0
        for hist, extra in cases:
            matcher = FastSuffixMatcher(hist, max_graft=8)
            original = matcher.match()
            self.assertEqual(original, _suffix_reference(hist, [], 8, 4, 6))
            for hi in range(3, 7):
                for lo in range(3, hi + 1):
                    for limit in (0, 1, 7, 16):
                        want = _suffix_reference(hist, extra, limit, lo, hi)
                        self.assertEqual(matcher.match_after(extra, limit, lo, hi), want)
                        queries += 1
            self.assertEqual(matcher.match(), original)
            self.assertEqual(matcher.match_after([]), _suffix_reference(hist, [], 16, 3, 6))
            matcher.extend([0, 1, 2, 3])
            self.assertEqual(matcher.match_after(extra),
                             _suffix_reference(hist + [0, 1, 2, 3], extra, 16, 3, 6))
        matcher = FastSuffixMatcher([1, 2, 3, 77, 1, 2, 3])
        self.assertEqual(matcher.match(), [])  # 3-grams never enable a root graft
        self.assertEqual(matcher.match_after([], max_len=1), [77])
        for args in (([V],), ([-1],), ([], -1), ([], 1, 2, 6), ([], 1, 4, 3), ([], 1, 3, 7)):
            with self.assertRaises(RuntimeError):
                matcher.match_after(*args)
        self.assertEqual(matcher.match_after([], max_len=1), [77])
        REPORT["match_after_reference_queries"] = queries

    def test_gpu_tip31_seed(self):
        draft = object.__new__(DFlash2Engine)
        b = draft.buf = df._Scratch("cpu", 16)
        self.assertIsNone(b.history)
        before = b.nbytes
        b.enable_gpu_history()
        self.assertEqual(df.HIST_CAP, 16384)
        self.assertEqual(b.nbytes - before, 65536 + 4)
        self.assertEqual((b.hist_tokens.shape, b.hist_len.shape), ((16384,), (1,)))
        self.assertEqual((b.hist_tokens.dtype, b.hist_len.dtype), (df.INT, df.INT))
        addresses = b.hist_tokens.data_ptr(), b.hist_len.data_ptr()
        self.assertEqual(addresses[1] - addresses[0], 65536)
        self.assertEqual(b.tip_hit.data_ptr() - b.packet.data_ptr(), 388)
        # Start a shorter request on the same storage after a full wrapped one.
        for size in (0, 1, 8190, 8191, 8192, 16382, 16383, 16384, 17011, 5):
            ids = list(range(size))
            prompt = torch.tensor(ids).view(1, size) if size % 2 else ids
            b.hist_len.fill_(19000)
            draft.seed_gpu_history(prompt, V - 1)
            expected = [*ids[1 - df.HIST_CAP:], V - 1]
            self.assertEqual(int(b.hist_len), len(expected))
            self.assertEqual(b.hist_tokens[:len(expected)].tolist(), expected)
            self.assertEqual((b.hist_tokens.data_ptr(), b.hist_len.data_ptr()), addresses)
        with self.assertRaises(ValueError):
            draft.seed_gpu_history([], V)

    def test_gpu_tip31_ring_search(self):
        key = [1, 2, 3, 4, 5, 6]
        tail = list(range(101, 110)) + key
        # Each row supplies the committed history including the anchor, the
        # draft excluding it, and an explicit expected continuation prefix.
        cases = [
            ([*key, 60, 7, 4, 5, 6, 30], tail, [60]),       # longer beats newer
            ([*key, 60, *key, 61], tail, [61, 101]),        # recency, crosses join
            ([4, 5, 6, 30], tail, [30, 101]),              # exact 3-gram at 0
            ([5, 6, 20], tail, []),                        # never a 2-gram
            ([91], key + [7, 8, 9] + key, [7, 8, 9, *key]),
            ([1, 2, 3], [4, 5, 6, 70, 71, 72] + key, [70, 71]),  # key crosses join
            ([0] * df.HIST_CAP, [0] * 15, [0]),           # overlapping live copies
            ([*key], tail, [101, 102]),                    # history ends on key
            ([99] * 16381 + key + [74, 75, 76], tail, [74, 75]),  # key wraps
            ([99] * 16377 + key + [81, 82, 83], tail, [81, 82, 83]),  # reply wraps
            ([*key, 45] + [99] * 8192, tail, [45]),       # beyond the old horizon
            ([*key, 45] + [99] * df.HIST_CAP, tail, []),  # evicted match
            ([91] * 10000 + key + [46] + [91] * 16377, tail, [46]),  # oldest retained
        ]
        rng = random.Random(3108192)
        for size in (1, 2, 3, 17, 255, 256, 257, 8190, 8191, 8192, 8193, 16383, 16384, 16385, 16513):
            for depth in range(12, 16):
                for alphabet in (4, V):
                    hist = rng.choices(range(alphabet), k=size)
                    extra = rng.choices(range(alphabet), k=depth)
                    if size > 6:
                        n = rng.randrange(3, 7)
                        start = rng.randrange(size - n)
                        extra[-n:] = hist[start:start + n]
                    cases.append((hist, extra, None))
        checks = 0
        for hist, extra, prefix in cases:
            ring = [-1] * df.HIST_CAP
            for i, token in enumerate(hist):
                ring[i % df.HIST_CAP] = token
            spine = [hist[-1], *extra]
            matcher = FastSuffixMatcher(hist[-df.HIST_CAP:])
            # Compare the per-thread native C++ search, the independent lane
            # model and the hash index. All three use the same retained window.
            native = df.cuda._tip31_score_cpu(ring, len(hist), spine)
            for limit in (1, 7, 31 - len(extra)):
                result, suffix = _ring_search(ring, len(hist), spine, limit)
                self.assertEqual(result, native)
                self.assertEqual(suffix, matcher.match_after(extra, max_len=limit))
                if prefix is not None:
                    if prefix:
                        self.assertEqual(suffix[:len(prefix)], prefix[:limit])
                    else:
                        self.assertEqual(suffix, [])
                checks += 1
        REPORT["gpu_tip31_search"] = dict(windows=len(cases), queries=checks, mismatches=0)

    def test_match_after_timing(self):
        rng = random.Random(3100)
        prompt = rng.choices(range(V), k=262144)
        matcher = FastSuffixMatcher(prompt, max_graft=0)
        samples = {}
        for mode in ("novel", "history", "self"):
            queries = []
            for _ in range(5000):
                if mode == "history":
                    i = rng.randrange(len(prompt) - 31)
                    spine = prompt[i:i + 15]
                else:
                    spine = rng.sample(range(V), 15)
                    if mode == "self":
                        spine[-6:] = spine[:6]
                queries.append(spine)
            for spine in queries[:100]:
                matcher.match_after(spine)
            elapsed = []
            for spine in queries:
                start = time.perf_counter_ns()
                result = matcher.match_after(spine, max_len=16, min_n=3, max_n=6)
                elapsed.append(time.perf_counter_ns() - start)
                if mode != "novel":
                    self.assertEqual(len(result), 16 if mode == "history" else 9)
            elapsed.sort()
            samples[mode] = {f"p{q}": elapsed[math.ceil(len(elapsed) * q / 100) - 1] / 1000
                             for q in (50, 90, 99)}
            self.assertLess(samples[mode]["p99"], 10., (mode, samples[mode]))
        REPORT["match_after_us_262144_prompt"] = samples

    def test_suffix_timing(self):
        # Record host measurements without a wall-clock assertion on loaded hosts.
        rng = random.Random(8916)
        prompt = rng.choices(range(V), k=262144)
        results = {}
        for width in (4, 8, 16):
            for mode in ("novel", "repeat"):
                chunks = [rng.sample(range(V), width) if mode == "novel" else prompt[i:i + width]
                          for i in range(0, width * 3000, width)]
                matcher = FastSuffixMatcher(prompt, 8)
                samples = []
                for chunk in chunks:
                    start = time.perf_counter_ns()
                    matcher.extend(chunk)
                    matcher.match()
                    samples.append(time.perf_counter_ns() - start)
                samples.sort()
                results[f"{mode}_{width}"] = {f"p{q}": samples[len(samples) * q // 100] / 1000
                                              for q in (50, 90, 99)}
        REPORT["suffix_extend_match_us_262144_prompt"] = results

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

    @staticmethod
    def _stub_engine(b):
        draft = object.__new__(DFlash2Engine)
        draft.buf, draft.device = b, b.context.device
        draft.max_graft, draft.graph, draft._graph_key, draft._stream = 0, None, None, None
        draft.use_gpu_tip31 = False
        q = lambda label: df.Q4(label, None, None)
        draft.emb_packed, draft.emb_scale, draft.emb_offset = "embedded", None, None
        draft._head, draft.fc = q("head"), q("fc")
        draft.hot_vocab_ids = None
        draft._banks = tuple((f"k{i}", f"v{i}") for i in range(5))
        draft.layers = tuple(df.Layer(f"input{i}", f"post{i}", "qw", "kw", q(f"qkv{i}"),
                                      q(f"kv{i}"), q(f"o{i}"), q(f"gu{i}"), q(f"down{i}"),
                                      "ba", "wa", "bm", "wm") for i in range(5))
        draft.weights = df.Weights(draft.fc, "hidden", "final", "sel", "prev", "next", draft.layers)
        return draft

    def test_launch_schedule(self):
        # Trace the actual launch function with host tensors. This checks all
        # cross-phase aliases and layer order without constructing a CUDA graph.
        b = df._Scratch("cpu")
        draft = self._stub_engine(b)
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
            self.assertEqual(kernels.topk16_vocab.call_args.args[-2:], (V, None))
            self.assertIs(kernels.selector_lattice_tree.call_args.args[7], b.masks_i32)
            self.assertEqual(kernels.selector_lattice_tree.call_args.args[-4:], (16, 2., 8, False))
            REPORT["draft_extension_calls"] = len(kernels.mock_calls)
            b.masks_i32[:16] = torch.tensor([(2 << i) - 1 for i in range(16)])
            draft._launch((16, 2., 8, False), torch.uint16)
            self.assertEqual(b.masks_u16.tolist(), b.masks_i32[:16].tolist())
            self.assertEqual(int(b.masks_u16[-1]), 65535)
        draft._head, draft.hot_vocab_ids = df.Q4("hot_head", None, None), torch.arange(32768)
        draft.buf = b = df._Scratch("cpu", 32768)
        b.enable_graft()
        b.masks_u16.zero_()
        with patch.object(df, "cuda") as kernels:
            draft._launch((32, 2., 8, False), df.INT, 6)
            self.assertEqual(len(kernels.mock_calls), REPORT["draft_extension_calls"])
            self.assertEqual(kernels.w4a16_q4_gemm_b1.call_args.args[1], "hot_head")
            self.assertIs(kernels.w4a16_q4_gemm_b1.call_args.args[-1], b.logits)
            self.assertIs(kernels.topk16_vocab.call_args.args[0], b.logits)
            self.assertEqual(kernels.topk16_vocab.call_args.args[-2], 32768)
            self.assertIs(kernels.topk16_vocab.call_args.args[-1], draft.hot_vocab_ids)
            call = kernels.selector_lattice_tree.call_args
            self.assertIs(call.args[7], b.masks_i32)
            self.assertEqual(call.args[-4:], (32, 2., 8, False))
            self.assertEqual(call.kwargs["max_graft"], 6)
            self.assertIsNone(call.kwargs["tip_query"])
            self.assertEqual(kernels.w4a16_q4_gemm_b1.call_args_list[0].args[0].shape, (16, 5 * D))
            self.assertIs(call.kwargs["graft_tokens"], b.graft_tokens)
            self.assertIs(call.kwargs["graft_len_gpu"], b.graft_len_gpu)
            self.assertEqual(b.masks_u16.tolist(), [0] * 16)
        b.enable_tip()
        for rows in (16, 32):
            with patch.object(df, "cuda") as kernels:
                draft._launch((32, 2., 8, False), df.INT, 6, True, rows)
                self.assertEqual(len(kernels.mock_calls), REPORT["draft_extension_calls"])
                self.assertIs(kernels.selector_lattice_tree.call_args.kwargs["tip_query"], b.tip_query)
                gemms = kernels.w4a16_q4_gemm_b1.call_args_list
                self.assertEqual(gemms[0].args[0].shape, (rows, 5 * D))
                self.assertEqual(gemms[0].args[0].data_ptr(), b.taps.data_ptr())
                self.assertEqual(kernels.rms_norm.call_args_list[0].args[0].shape, (rows, D))
                for kv, scatter in zip(gemms[1:6], kernels.inject_kv_scatter.call_args_list):
                    self.assertEqual(kv.args[0].shape, (rows, D))
                    self.assertEqual(kv.args[-1].shape, (rows, 2048))
                    self.assertIs(kv.args[-1], scatter.args[0])
                    self.assertIs(scatter.args[-1], b.count)
                self.assertEqual([g.args[0].shape[0] for g in gemms[6:]], [16] * 20 + [15])
        options = dict(tau_high_conf=1.25, gap_lo=2.5, gap_hi=5., tip_min_depth=12, tip_max_candidates=2)
        b.enable_tip(12, 2)
        with patch.object(df, "cuda") as kernels:
            draft._launch((32, 2., 6, False), df.INT, 6, True, 32, **options)
            self.assertEqual(len(kernels.mock_calls), REPORT["draft_extension_calls"])
            selector = kernels.selector_lattice_tree
            self.assertEqual(selector.call_count, 1)
            self.assertEqual(selector.call_args.args[-4:], (32, 2., 6, False))
            self.assertIs(selector.call_args.kwargs["tip_query"], b.tip_query)
            self.assertEqual({k: selector.call_args.kwargs[k] for k in options}, options)

    def test_adaptive_tip_capture(self):
        options = dict(tau_high_conf=1.25, gap_lo=2.25, gap_hi=5.5,
                       tip_min_depth=12, tip_max_candidates=2)
        dec = _cpu_decoder(32, use_tip_graft=True, max_branch=6, long_ctx_threshold=65536, **options)
        draft = object.__new__(DFlash2Engine)
        draft.buf, draft.device = dec.draft_engine.buf, torch.device("cpu")
        draft.max_graft, draft.graph, draft._graph_key, draft._stream = 0, None, None, None
        draft._launch = Mock()
        dec.draft_engine = draft
        b = draft.buf
        query, reply = b.tip_query, b.tip_reply
        with patch.object(df.torch, "cuda") as backend:
            backend.CUDAGraph.side_effect = lambda: Mock()
            dec.capture_graphs()
            self.assertEqual(backend.CUDAGraph.call_count, 4)
            for args, kwargs in draft._launch.call_args_list:
                self.assertEqual(args[0][1:], (2., 6, False))
                self.assertEqual(args[3], args[0][0] == 32)
                self.assertEqual({k: kwargs[k] for k in options}, options)
            b.enable_tip()  # a second decoder requests the default packet
            dec.capture_graphs()
            self.assertIs(b.tip_query, query)
            self.assertIs(b.tip_reply, reply)
            self.assertEqual(backend.CUDAGraph.call_count, 4)
            with patch.object(df, "cuda") as kernels:
                draft.apply_tip_graft(12, 19)
                self.assertEqual(kernels.apply_tip_graft.call_args.args[-2:], (12, 32))
                self.assertEqual(len(kernels.apply_tip_graft.call_args.args[4]), 19)
            for expected, change in enumerate((dict(gap_hi=6.), dict(gap_lo=3.),
                                                dict(tau_high_conf=None), dict(tip_min_depth=15),
                                                dict(tip_max_candidates=1)), start=2):
                options.update(change)
                draft.capture_graph(32, 2., 6, use_tip_graft=True, long_ctx_budget=16, **options)
                self.assertEqual(backend.CUDAGraph.call_count, 4 * expected)
            self.assertEqual(b.tip_query.nbytes, 136)
            draft.capture_graph(16, tau_high_conf=1.25)
            self.assertFalse(draft._launch.call_args.args[3])
            self.assertEqual(draft._launch.call_args.kwargs["tau_high_conf"], 1.25)
            backend.init.assert_not_called()
            backend._lazy_init.assert_not_called()

    def test_tip_graph_variants(self):
        for options in (dict(budget=19), dict(budget=32, dtype=torch.uint16),
                        dict(budget=32, tip_max_len=0), dict(budget=32, tip_max_len=17),
                        dict(budget=32, tip_gap_thresh=float("nan")),
                        dict(budget=32, long_ctx_threshold=-1),
                        dict(budget=32, long_ctx_budget=0),
                        dict(budget=32, widths=(1, 32), long_ctx_threshold=1)):
            with self.assertRaises(ValueError):
                _cpu_decoder(use_tip_graft=True, **options)
        dec = _cpu_decoder(32, use_tip_graft=True, long_ctx_threshold=65536, use_ngram_graft=True)
        draft = object.__new__(DFlash2Engine)
        draft.buf, draft.device = dec.draft_engine.buf, torch.device("cpu")
        draft.max_graft, draft.graph, draft._graph_key, draft._stream = 6, None, None, None
        draft._launch = Mock()
        dec.draft_engine = draft
        # Only fake streams and fake graphs are used. Exercise the real policy
        # cache and replay dispatch without permitting any CUDA calls.
        with patch.object(df.torch, "cuda") as backend:
            backend.CUDAGraph.side_effect = lambda: Mock()
            dec.capture_graphs()
            dec.spec_engine.capture_graphs.assert_called_once_with((1, 16, 32))
            variants = {(args[0][0], args[2], args[3], kw["inject_rows"])
                        for args, kw in draft._launch.call_args_list}
            self.assertEqual(variants, {(32, 6, True, 16), (32, 6, True, 32),
                                        (16, 0, False, 16), (16, 0, False, 32)})
            dec.capture_graphs()
            self.assertEqual(backend.CUDAGraph.call_count, 4)
            for active, previous in ((32, 0), (32, 16), (32, 17), (16, 32), (16, 16)):
                graph = draft._graphs[active, 32 if previous > 16 else 16][0]
                before = graph.replay.call_count
                tokens, masks, depths = draft.inject_and_draft(budget=active, pending_count=previous)
                self.assertEqual(graph.replay.call_count, before + 1)
                self.assertEqual(len(tokens), active)
                for got, expected in zip((tokens, masks, depths), dec._verify_inputs):
                    self.assertEqual(got.data_ptr(), expected.data_ptr())
            draft.inject_and_draft()
            with patch.object(df, "cuda") as kernels:
                b = draft.buf
                draft.apply_tip_graft(15, 16)
                args = kernels.apply_tip_graft.call_args.args
                for got, expected in zip(args[:6], (b.tokens, b.masks_i32, b.depths, b.parents,
                                                     b.tip_tokens, b.tip_len_gpu)):
                    self.assertIs(got, expected)
                self.assertEqual(args[-2:], (15, 32))
                self.assertIs(draft.match_and_gather_taps(None, None), b.packet)
                self.assertEqual(kernels.match_and_gather_taps.call_args.args[-2:], (32, 32))
            # Reusing this draft with tip mode off must drop the wider graphs.
            draft.capture_graph(32)
            self.assertEqual(set(draft._graphs), {(32, 16)})
            backend.init.assert_not_called()
            backend._lazy_init.assert_not_called()

    def test_path32_tap_gather(self):
        b = df._Scratch("cpu", 16)
        taps = torch.randint(-128, 128, (32, 5, D)).bfloat16()
        b.parents.copy_(torch.arange(-1, 31))
        b.tokens.copy_(torch.arange(32) + 101000)
        for n in range(1, 33):
            b.context.fill_(2033)
            b.taps.fill_(256)
            preds = b.tokens + 1
            preds[n - 1] = V - 1
            _match_packet(b, preds, taps, 32)
            self.assertEqual((int(b.start), int(b.context), int(b.count)), (2033, 2033 + n, n))
            self.assertEqual(int(b.anchor), V - 1)
            self.assertEqual(b.slots[:n].tolist(), list(range(n)))
            self.assertTrue(torch.equal(b.emitted[:n], preds[:n]))
            self.assertTrue(torch.equal(b.taps[:n], taps[:n]))
            self.assertTrue(bool((b.taps[n:] == 256).all()))
        # A four-token tip at slots 28..31 must gather a non-contiguous path.
        path = [*range(16), *range(28, 32)]
        b.parents[16:28] = 0
        b.parents[28] = 15
        b.tokens[16:28] = 0
        b.tokens[28:] = torch.arange(101016, 101020)
        _match_packet(b, b.tokens + 1, taps, 32)
        self.assertEqual(int(b.count), 20)
        self.assertEqual(b.slots[:20].tolist(), path)
        self.assertTrue(torch.equal(b.taps[:20], taps[path]))
        _match_packet(b, b.tokens + 1, taps, 32, max_emit=16)
        self.assertEqual(int(b.count), 16)

    def test_generate_sampling_before_prefill_and_greedy_reset(self):
        dec = _cpu_decoder(16)
        spec = dec.spec_engine
        events = Mock()
        spec.max_seq_len = 128
        spec.set_sampling = events.set_sampling
        spec.prefill_with_taps = events.prefill
        events.prefill.return_value = (42, None, 0)
        dec.draft_engine.inject_prefill_taps = Mock()
        greedy = dict(temperature=0.0, top_p=1.0, top_k=0, seed=None)
        sampled = dict(temperature=1.0, top_p=0.875, top_k=256, seed=2**64 - 1)
        with patch.object(df.torch, "cuda") as backend:
            backend.max_memory_allocated.return_value = backend.memory_allocated.return_value = 0
            for options, expected in ((sampled, sampled), ({}, greedy)):
                events.reset_mock()
                ids, stats = dec.generate([3, 4], 1, (), 16, **options)
                self.assertEqual(ids, [42])
                self.assertEqual(events.mock_calls, [
                    call.set_sampling(**expected), call.prefill([3, 4], tail_len=W, chunk_size=16)])
                for key in ("temperature", "top_p", "top_k"):
                    self.assertEqual(stats[key], expected[key])
            events.reset_mock()
            ids, stats = dec.generate([3], 0, **sampled)
            self.assertEqual((ids, events.mock_calls), ([], []))
            self.assertEqual((stats["temperature"], stats["top_p"], stats["top_k"]), (1., .875, 256))
            del spec.set_sampling
            self.assertEqual(dec.generate([3], 1)[0], [42])
        with self.assertRaisesRegex(NotImplementedError, "set_sampling"):
            dec.generate([3], 1, temperature=1.0)

    def test_generate_rejects_invalid_sampling_before_capture(self):
        dec = _cpu_decoder(16)
        dec.spec_engine.set_sampling = Mock()
        invalid = dict(temperature=[-0.01, math.inf, -math.inf, math.nan, 10**400, True, "1", None],
                       top_p=[0, -0.5, 1.01, math.nan, math.inf, True, "0.9", None],
                       top_k=[-1, 257, 1.0, True, "2", None],
                       seed=[False, 1.0, "1"])
        for key, values in invalid.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    dec.generate([3], **{key: value})
        dec.spec_engine.capture_graphs.assert_not_called()
        dec.spec_engine.set_sampling.assert_not_called()

    def test_decoder_widths_and_masks(self):
        native = (1, 2, 4, 6, 8, 12, 16, 24, 32)
        for dtype, end in ((df.INT, 32), (torch.uint16, 16)):
            for budget in range(1, end + 1):
                dec = _cpu_decoder(budget, dtype)
                width = next(m for m in native if m >= budget)
                self.assertEqual(dec.verify_m, width)
                b = dec.draft_engine.buf
                tokens, masks, depths = dec._verify_inputs
                self.assertEqual((len(tokens), len(masks), len(depths)), (width,) * 3)
                self.assertEqual(masks.dtype, dtype)
                self.assertEqual(masks.data_ptr(), (b.masks_i32 if dtype == df.INT else b.masks_u16).data_ptr())
                self.assertEqual(dec._root_inputs[1].data_ptr(), masks.data_ptr())
                self.assertEqual((masks.long() & 0xffffffff).tolist(), [1 << i for i in range(width)])
                self.assertEqual(b.parents[budget:width].tolist(), [-1] * (width - budget))
                self.assertIsNone(b.graft_packet)
                dec.capture_graphs()
                dec.spec_engine.capture_graphs.assert_called_once_with((1, width) if width > 1 else (1,))
                dec.draft_engine.capture_graph.assert_called_once_with(
                    budget, 2., 8, False, mask_dtype=dtype, max_graft=0)
        self.assertEqual(_cpu_decoder(5, torch.uint16, (1, 12, 16)).verify_m, 12)
        self.assertEqual(_cpu_decoder(20, widths=(1, 16, 32)).verify_m, 32)
        with self.assertRaisesRegex(ValueError, "int32"):
            _cpu_decoder(17, torch.uint16)
        with self.assertRaisesRegex(ValueError, "No supported"):
            _cpu_decoder(25, widths=(1, 16, 24))
        with self.assertRaises(ValueError):
            _cpu_decoder(24, max_graft=9)
        self.assertEqual(_cpu_decoder(24, use_ngram_graft=True).max_graft, 6)
        self.assertEqual(_cpu_decoder(24, max_graft=8).max_graft, 8)
        self.assertIsNone(_cpu_decoder(19, max_graft=8).draft_engine.buf.graft_packet)
        self.assertIsNone(_cpu_decoder(32, max_graft=0, use_ngram_graft=True).draft_engine.buf.graft_packet)
        REPORT["verifier_native_widths"] = native

    def test_wide_commit_and_graft_packet(self):
        first = 120000  # global ID outside the mock 16-row draft vocabulary
        for budget in (24, 32):
            path = [0, 1, *range(18, budget)]
            length = len(path)
            for partial in (False, True):
                dec = _cpu_decoder(budget, use_ngram_graft=True, max_graft=6)
                spec, draft = dec.spec_engine, dec.draft_engine
                b = draft.buf
                dec.capture_graphs()
                draft.capture_graph.assert_called_once_with(budget, 2., 8, False, mask_dtype=df.INT, max_graft=6)
                spec.position, spec.max_seq_len = 100, 8192
                b.context.fill_(100)
                b.parents[1:17] = 0
                b.parents[17] = 2
                b.parents[path[1:]] = torch.tensor(path[:-1], dtype=df.INT)
                masks, depths = _tree_layout(b.parents[:budget].tolist())
                b.masks_i32[:budget] = torch.tensor(masks, dtype=torch.long).int()
                b.depths[:budget] = torch.tensor(depths)
                gpu, cpu, staged = [], [], []

                def propose():
                    count = int(b.graft_len_gpu)
                    staged.append(b.graft_tokens[:count].tolist())
                    b.tokens[:budget] = torch.arange(budget)
                    b.tokens[path] = torch.arange(length) + b.anchor

                def verify(tokens, masks, depths):
                    self.assertEqual(masks.data_ptr(), b.masks_i32.data_ptr())
                    self.assertEqual(len(tokens), budget)
                    self.assertEqual(depths[path].tolist(), list(range(length)))
                    return tokens + 1, torch.arange(budget)

                def commit_gpu(slots, count, *, host_count):
                    self.assertIs(slots, b.slots)
                    self.assertIs(count, b.count)
                    self.assertEqual(host_count, int(count))
                    self.assertEqual(b.taps[:host_count, 0, 0].tolist(), path)
                    gpu.append(slots[:host_count].tolist())
                    spec.position += host_count

                def commit(slots):
                    cpu.append(slots)
                    spec.position += len(slots)

                draft.inject_and_draft = propose
                draft.match_and_gather_taps = lambda *args: _match_packet(b, *args)
                spec.verify_step, spec.commit_tree_gpu, spec.commit_tree = verify, commit_gpu, commit
                matcher = FastSuffixMatcher([1, 2, 3, *range(first, first + 7), 1, 2, 3], 6)
                if not partial:
                    dec._slots = None  # full commits must never construct the host slot list
                eos = {first + length + 3} if partial else set()
                out, cycles, reason = dec._decode(first, 1 + length * (2 if partial else 1), eos, matcher)
                self.assertEqual(out, list(range(first, first + length + (4 if partial else 1))))
                self.assertEqual((cycles, reason), (2, "eos") if partial else (1, "length"))
                self.assertEqual(staged, [list(range(first + 1, first + 7))] + ([[]] if partial else []))
                self.assertEqual(gpu, [path])
                self.assertEqual(cpu, [path[:3]] if partial else [])
                self.assertEqual(int(b.anchor), out[-1])
                self.assertEqual(int(b.count), 3 if partial else length)
                self.assertEqual(spec.position, int(b.context))
                self.assertEqual(spec.position, 100 + len(out) - 1)
        REPORT["accepted_slots_m32"] = path
        REPORT["readback_bytes"] = b.packet.nbytes
        REPORT["graft_upload_bytes"] = b.graft_packet.nbytes

    def test_hot_draft_against_cpu_greedy(self):
        # A synthetic full-vocabulary verifier forces a unique out-of-slice
        # correction every fourth step. No four-token context repeats.
        hot = [1000 + 37 * i for i in reversed(range(16))]

        def target(token, pos):
            return 190000 + pos if pos % 4 == 3 else hot[(token + pos) % 16]

        greedy = [180000]
        for pos in range(37):
            greedy.append(target(greedy[-1], pos))
        self.assertTrue(any(t not in hot for t in greedy[1:]))
        scores = torch.zeros(15, 16, 16)
        scores[:, :, 0] = 30.
        for budget in range(1, 33):
            dec = _cpu_decoder(budget, use_ngram_graft=True)
            spec, draft = dec.spec_engine, dec.draft_engine
            b = draft.buf
            spec.position, spec.max_seq_len = 0, 200
            matcher = FastSuffixMatcher() if dec.max_graft else None
            if matcher is not None:
                b.graft_len_gpu.fill_(6)  # stale data from the previous request

            def propose():
                if matcher is not None:
                    self.assertEqual(int(b.graft_len_gpu), 0)
                anchor = token = int(b.anchor)
                ids = []
                for depth in range(15):
                    local = (token + spec.position + depth) % 16
                    ids.append(hot[local:] + hot[:local])
                    token = hot[local]
                tree = _cached_frontier(anchor, ids, scores, budget, 2., 8)
                for dst, src in zip((b.tokens, b.parents, b.depths, b.masks_i32), tree):
                    dst[:budget].copy_(torch.tensor(src, dtype=torch.long))

            def verify(tokens, masks, depths):
                self.assertEqual(int(tokens[0]), greedy[spec.position])
                preds = [target(t, spec.position + d) for t, d in zip(tokens.tolist(), depths.tolist())]
                return torch.tensor(preds), torch.arange(len(tokens))

            def commit(slots):
                spec.position += len(slots)

            draft.inject_and_draft = propose
            draft.match_and_gather_taps = lambda *args: _match_packet(b, *args)
            spec.verify_step, spec.commit_tree = verify, commit
            with patch.object(dec, "_stage_graft", wraps=dec._stage_graft) as stage:
                out, cycles, reason = dec._decode(greedy[0], len(greedy), set(), matcher)
                self.assertEqual(stage.call_count, int(matcher is not None))
            self.assertEqual(out, greedy)
            self.assertEqual(reason, "length")
            self.assertEqual(spec.position, len(greedy) - 1)
            self.assertEqual(int(b.context), spec.position)
            self.assertEqual(int(b.anchor), out[-1])
            if budget == 1:
                self.assertEqual(cycles, len(greedy) - 1)
            else:
                self.assertLess(cycles, len(greedy) - 1)
        REPORT["cpu_synthetic_greedy"] = dict(budgets=32, tokens_per_case=len(greedy), mismatches=0)

    def _mock_gpu_tip31(self, stack, backend, trace, propose, prompt):
        """Keep the real capture, replay dispatch, packet, history seed and decoder."""
        dec = trace.dec
        spec, b = dec.spec_engine, dec.draft_engine.buf
        draft = dec.draft_engine = self._stub_engine(b)
        draft.inject_prefill_taps = Mock()
        trace.replays = []
        trace.readbacks = trace.tip_copies = trace.seed_copies = 0
        self.assertFalse(hasattr(dec, "_tip_host") or hasattr(dec, "_tip_reply"))
        stack.enter_context(patch.object(dec, "_try_tip", side_effect=AssertionError("host tip")))
        stack.enter_context(patch.object(FastSuffixMatcher, "match_after", side_effect=AssertionError("host lookup")))
        if not dec.max_graft:
            stack.enter_context(patch.object(df, "FastSuffixMatcher", side_effect=AssertionError("host index")))
        native = df.cuda
        kernels = stack.enter_context(patch.object(df, "cuda"))
        kernels._SuffixIndex = native._SuffixIndex  # optional root graft
        kernels._tip31_score_cpu = native._tip31_score_cpu
        copy = torch.Tensor.copy_

        def count_copy(dst, src, *args, **kwargs):
            if src is b.tip_query or dst is b.tip_reply:
                trace.tip_copies += 1
            if dst is b.masks_i32:
                self.assertIs(src, b._padding_masks)
            if dst is b.history:
                trace.seed_copies += 1
                self.assertFalse(trace.replays)
            if dst is dec._host or src is b.packet:
                self.assertIs(dst, dec._host)
                self.assertIs(src, b.packet)
                trace.readbacks += 1
                self.assertEqual(trace.readbacks, len(trace.widths))  # after verification
            return copy(dst, src, *args, **kwargs)

        stack.enter_context(patch.object(torch.Tensor, "copy_", count_copy))

        @contextmanager
        def capture(graph, *, stream):
            kernels.reset_mock()
            yield
            calls = [c[0] for c in kernels.mock_calls]
            selector = kernels.selector_lattice_tree.call_args
            active = selector.args[10]
            rows = len(kernels.w4a16_q4_gemm_b1.call_args_list[0].args[0])
            self.assertEqual(selector.args[11:], dec.policy[1:])
            for key, value in dec._selector_options.items():
                self.assertEqual(selector.kwargs[key], value)
            self.assertEqual(calls.count("selector_lattice_tree"), 1)
            self.assertEqual(calls.count("gpu_tip31_graft"), int(active >= 20))
            tip = kernels.gpu_tip31_graft.call_args
            if active >= 20:
                self.assertEqual(calls[-2:], ["selector_lattice_tree", "gpu_tip31_graft"])
                self.assertIs(selector.kwargs["tip_query"], b.tip_query)
                for got, want in zip(tip.args, (b.tip_query, b.hist_tokens, b.hist_len, b.tokens,
                                               b.masks_i32, b.depths, b.parents)):
                    self.assertIs(got, want)
                self.assertEqual(tip.args[7:], (active, dec.tip_max_len, dec.tip_gap_thresh))
                self.assertIs(tip.kwargs["tip_hit"], b.tip_hit)
                self.assertIs(tip.kwargs["ctx_len_gpu"], b.context)
            else:
                self.assertIsNone(selector.kwargs["tip_query"])

            def replay():
                self.assertEqual(rows, 32 if int(b.count) > 16 else 16)
                trace.replays.append((active, rows))
                self.assertEqual(int(b.hist_tokens[(int(b.hist_len) - 1) % df.HIST_CAP]), int(b.anchor))
                propose(budget=active, pending_count=int(b.count))
                if tip is not None:
                    kw = tip.kwargs
                    settings = {k: kw[k] for k in dec._tip_policy._fields}
                    graft = _gpu_tip31_model(b, *tip.args[7:], kw["tip_min_depth"],
                                             kw["tip_max_candidates"], kw["last_tip_pos"], **settings)
                    if graft:
                        trace.grafts.append(graft)
            graph.replay.side_effect = replay

        def match(preds, tokens, parents, taps, inject, slots, emitted, count, anchor, pos,
                  ctx, budget, max_emit, hist_tokens, hist_len, stop):
            self.assertIs(hist_tokens, b.hist_tokens)
            self.assertIs(hist_len, b.hist_len)
            self.assertEqual(max_emit, 32 if budget >= 20 else 16)
            _match_packet(b, preds, taps, budget, max_emit)
            h, n = int(hist_len), int(count)
            self.assertEqual(h, min(len(prompt) + 1, df.HIST_CAP) + spec.position - len(prompt))
            n = _clip_count(stop, int(pos), emitted[:n].tolist())
            hist_tokens[(h + torch.arange(n)) % df.HIST_CAP] = emitted[:n].int()
            hist_len.add_(n)
            self.assertEqual(int(hist_tokens[(h + n - 1) % df.HIST_CAP]), int(emitted[n - 1]))

        backend.CUDAGraph.side_effect = lambda: Mock()
        backend.graph.side_effect = capture
        kernels.match_and_gather_taps.side_effect = match

    def _run_cpu_tip(self, *, start=65520, room=1024, limit=33, eos_at=None, gap=5.,
                     corrupt=None, match=True, base_depth=15, competing=False, wrong_at=None, **options):
        """Run generate and the native index with a synthetic position-dependent target."""
        options.setdefault("budget", 32)
        options.setdefault("use_tip_graft", not options.get("use_gpu_tip31"))
        dec = _cpu_decoder(**options)
        spec, draft = dec.spec_engine, dec.draft_engine
        b = draft.buf
        spec.position, spec.max_seq_len = start, start + room
        b.context.fill_(start)
        b.start.fill_(start)
        # Independent M=1 target. Every proposal can be checked against the
        # serial output even if the synthetic prompt supplies a wrong tip.
        serial = [120000]
        for step in range(256):
            serial.append(serial[-1] + 1 + step % 3)
        prompt = [7, 8, 9, *serial, 7, 8, 9] if match else [7, 8, 9]
        if corrupt is not None:
            prompt[3 + corrupt] = 90000
        prompt = [0] * (start - len(prompt)) + prompt
        trace = SimpleNamespace(widths=[], injections=[], grafts=[], full=[], partial=[], roots=[],
                                dec=dec, serial=serial)

        def propose(*, budget=None, pending_count=None):
            budget = budget or dec.policy[0]
            self.assertEqual(int(b.context), spec.position)
            if pending_count is not None:
                self.assertEqual(pending_count, int(b.count))
            trace.injections.append((budget, int(b.count)))
            if budget >= 20 and dec.max_graft:
                trace.roots.append(b.graft_tokens[:int(b.graft_len_gpu)].tolist())
            chain = min(budget, base_depth + 1)
            parents = [-1, *range(chain - 1)] + [0] * (budget - chain)
            siblings = int(competing)
            if siblings:
                parents[chain:chain + siblings] = [chain - 2] * siblings
            masks, depths = _tree_layout(parents)
            b.parents[:budget] = torch.tensor(parents)
            b.depths[:budget] = torch.tensor(depths)
            b.masks_i32[:budget] = torch.tensor(masks, dtype=df.LONG).int()
            offset = spec.position - start
            b.tokens[:chain] = torch.tensor(serial[offset:offset + chain])
            if wrong_at is not None:
                b.tokens[wrong_at] = 91000
            self.assertEqual(int(b.tokens[0]), int(b.anchor))
            b.tokens[chain:budget] = torch.arange(chain, budget)
            if siblings:
                # Only the final sibling completes the serial target path.
                b.tokens[chain - 1 + siblings] = b.tokens[chain - 1]
                b.tokens[chain - 1:chain - 1 + siblings] = torch.arange(90001, 90001 + siblings)
            if budget >= 20 and dec.use_tip_graft:
                b.values.zero_()
                b.values[:, 0].fill_(gap)
                _tip_query(b, budget, dec.tip_min_depth, dec.tip_max_candidates,
                           adaptive="tau_high_conf" in dec._selector_options)

        def apply(node, length):
            self.assertEqual(int(b.tip_len_gpu), length)
            trace.grafts.append((node, b.tip_tokens[:length].tolist()))
            _tip_patch(b, node, trace.injections[-1][0])

        def verify(tokens, masks, depths):
            width = len(tokens)
            trace.widths.append(width)
            self.assertEqual(int(tokens[0]), serial[spec.position - start])
            self.assertLess(spec.position + int(depths.max()), df.MAX_POSITION)
            if width > 1:
                self.assertEqual(tokens.data_ptr(), b.tokens.data_ptr())
                self.assertEqual(masks.data_ptr(), b.masks_i32.data_ptr())
                active = trace.injections[-1][0]
                self.assertEqual(b.parents[active:width].tolist(), [-1] * (width - active))
                self.assertEqual(len(set(zip(b.parents[:active].tolist(), tokens[:active].tolist()))), active)
                expected = _tree_layout(b.parents[:width].tolist())
                self.assertEqual(((masks.long() & 0xffffffff).tolist(), depths.tolist()), expected)
            return tokens + 1 + (spec.position - start + depths) % 3, torch.arange(width)

        def commit_gpu(slots, count, *, host_count):
            self.assertIs(slots, b.slots)
            self.assertEqual(host_count, int(count))
            trace.full.append(slots[:host_count].tolist())
            self.assertEqual(b.taps[:host_count, 0, 0].tolist(), trace.full[-1])
            spec.position += host_count

        def commit_cpu(slots):
            trace.partial.append(slots)
            self.assertEqual(b.taps[:len(slots), 0, 0].tolist(), slots)
            spec.position += len(slots)

        spec.prefill_with_taps = Mock(return_value=(serial[0], None, start))
        draft.inject_prefill_taps = Mock()
        draft.inject_and_draft, draft.apply_tip_graft = propose, apply
        draft.match_and_gather_taps = lambda *a, **kw: _match_packet(b, *a, **kw)
        spec.verify_step, spec.commit_tree_gpu, spec.commit_tree = verify, commit_gpu, commit_cpu
        eos = () if eos_at is None else (serial[eos_at],)
        with patch.object(df.torch, "cuda") as backend, ExitStack() as stack:
            backend.max_memory_allocated.return_value = 0
            backend.memory_allocated.return_value = 0
            if dec.use_gpu_tip31:
                self._mock_gpu_tip31(stack, backend, trace, propose, prompt)
            trace.out, trace.stats = dec.generate(prompt, max_new_tokens=limit, eos_ids=eos)
            if dec.use_gpu_tip31:
                self.assertEqual(trace.seed_copies, int(limit > 0))
                self.assertEqual(trace.tip_copies, 0)
                self.assertEqual(trace.readbacks, len(trace.widths))
                # Outside the cycles, generate fences graph setup, prefill and decode.
                self.assertEqual(backend.current_stream.return_value.synchronize.call_count,
                                 3 if limit else 0)
                self.assertEqual(trace.stats["tip_hits_primary"] + trace.stats["tip_hits_secondary"]
                                 + trace.stats["tip_root_hits"],
                                 len(trace.grafts))
            backend.init.assert_not_called()
            backend._lazy_init.assert_not_called()
        expected = min(limit, room + 1, df.MAX_POSITION - start + 1,
                       eos_at + 1 if eos_at is not None else limit)
        self.assertEqual(trace.out, serial[:expected])
        self.assertEqual(trace.stats["cycles"], len(trace.widths))
        self.assertEqual(trace.stats["decode_tokens"], max(0, expected - 1))
        self.assertEqual(spec.position, start + max(0, expected - 1))
        self.assertEqual(int(b.context), spec.position)
        if expected:
            self.assertEqual(int(b.anchor), trace.out[-1])
        if trace.partial:
            self.assertEqual(int(b.count), len(trace.partial[-1]))
            self.assertEqual(int(b.start), spec.position - int(b.count))
        return trace

    def test_gpu_tip31_serial_greedy(self):
        options = dict(use_gpu_tip31=True, use_ngram_graft=False, tau_high_conf=1.35,
                       gap_lo=4.5, gap_hi=8.5, max_branch=8, tip_max_candidates=2,
                       long_ctx_threshold=65536, long_ctx_budget=16)
        t = self._run_cpu_tip(start=65472, limit=113, **options)
        self.assertEqual(t.widths, [32, 32, 16, 16, 16])
        self.assertEqual(t.replays, [(32, 16), (32, 32), (16, 32), (16, 16), (16, 16)])
        self.assertEqual(t.full, [list(range(w)) for w in t.widths])
        self.assertEqual((t.stats["max_accepted"], t.stats["over16_cycles"]), (32, 2))
        self.assertEqual((t.stats["tip_hits_primary"], t.stats["tip_hits_secondary"]), (2, 0))
        t.dec.spec_engine.capture_graphs.assert_called_once_with((1, 16, 32))
        b = t.dec.draft_engine.buf
        self.assertEqual(int(b.hist_len), df.HIST_CAP + 112)
        self.assertEqual(b.hist_tokens[:112].tolist(), t.serial[1:113])
        REPORT["gpu_tip31_mock"] = dict(widths=t.widths, graph_replays=t.replays, generated_tokens=len(t.out),
            max_accepted=t.stats["max_accepted"], cycles=t.stats["cycles"], packet_copies=t.readbacks,
            tip_copies=t.tip_copies, seed_copies=t.seed_copies, mismatches=0)

    def test_gpu_tip31_candidates_and_correction(self):
        for depth in (12, 13, 14, 15):
            for secondary in (False, True):
                node = depth + int(secondary)
                t = self._run_cpu_tip(use_gpu_tip31=True, tip_min_depth=12, tip_max_len=19,
                                      base_depth=depth, competing=secondary, tip_max_candidates=2,
                                      limit=33 - int(secondary))
                self.assertEqual(t.grafts, [(node, t.serial[depth + 1:32 - int(secondary)])])
                self.assertEqual(t.stats["tip_hits_secondary"], int(secondary))
                self.assertEqual(t.full, [[*range(depth), *range(node, 32)]])
        # Both old flags can be supplied. The root index remains active but
        # only the graph may handle the tip, including after a correction.
        t = self._run_cpu_tip(use_gpu_tip31=True, use_tip_graft=True, use_ngram_graft=True,
                              corrupt=22, limit=55)
        self.assertEqual(t.full, [list(range(22)), list(range(32))])
        self.assertEqual(t.roots[0], t.serial[1:7])
        self.assertEqual(t.grafts[0][1][6], 90000)
        self.assertEqual(t.dec.draft_engine.buf.hist_tokens[:54].tolist(), t.serial[1:55])
        t = self._run_cpu_tip(use_gpu_tip31=True, tip_min_depth=12, tip_max_len=4, limit=21)
        self.assertEqual(t.full, [[*range(16), 28, 29, 30, 31]])

    def test_gpu_tip_protection_and_match_gates(self):
        opts = dict(use_gpu_tip31=True, tip_gap_thresh=0., tip_full_gap=8., tip_protect_slots=22)
        for gap, keep in ((5., 22), (7.875, 22), (8., 16), (9., 16)):
            t = self._run_cpu_tip(gap=gap, limit=49 - keep, **opts)
            self.assertEqual(t.full, [[*range(16), *range(keep, 32)]])
            self.assertEqual(t.grafts, [(15, t.serial[16:48 - keep])])
            self.assertEqual(t.dec.draft_engine.buf.tokens[16:keep].tolist(), list(range(16, keep)))
        # Corrupt the fourth ID back from the tip, leaving only a 3-gram.
        for gap, n, low, hit in ((4., 3, 3, True), (4., 3, 4, False),
                                 (5., 3, 4, True), (5., 4, 3, False)):
            t = self._run_cpu_tip(corrupt=12, limit=17, gap=gap, tip_min_match=n,
                                  tip_min_match_low_gap=low, tip_high_gap=5., **opts)
            self.assertEqual(bool(t.grafts), hit)
        for bad in (dict(tip_min_match=2), dict(tip_min_match=7), dict(tip_min_match_low_gap=7),
                    dict(tip_protect_slots=-1), dict(tip_protect_slots=31),
                    dict(tip_full_gap=float("nan")), dict(tip_high_gap=float("inf")),
                    dict(tip_root_gap=-1.e100), dict(tip_max_candidates=5)):
            with self.assertRaises(ValueError):
                _cpu_decoder(32, use_gpu_tip31=True, **bad)

    def test_gpu_tip_fourth_leaf(self):
        for depth in range(12, 16):
            for count in (3, 4):
                t = self._run_cpu_tip(use_gpu_tip31=True, tip_min_depth=12, tip_max_candidates=count,
                                      competing=3, base_depth=depth, tip_max_len=19,
                                      limit=30 if count == 4 else depth + 2)
                b = t.dec.draft_engine.buf
                self.assertEqual(b.tip_query.numel(), count * 34 + 1)
                self.assertEqual(int(b.tip_hit), 4 if count == 4 else 0)
                expected = [*range(depth), depth + 3]
                if count == 4:
                    expected.extend(range(depth + 4, 32))
                self.assertEqual(t.full, [expected])
                self.assertEqual(t.stats["tip_hits_secondary"], int(count == 4))

    def test_gpu_root_fallback(self):
        opts = dict(use_gpu_tip31=True, gap=2., tip_root_fallback=True, tip_root_gap=3.,
                    tip_max_candidates=4, tip_min_depth=12, limit=8)
        for shared in range(7):
            t = self._run_cpu_tip(base_depth=shared, **opts)
            self.assertEqual(t.stats["tip_root_hits"], int(shared < 6))
            self.assertEqual(t.grafts, [(shared, t.serial[shared + 1:7])] if shared < 6 else [])
            self.assertEqual(t.full, [[*range(shared + 1), *range(26 + shared, 32)]])
            b = t.dec.draft_engine.buf
            self.assertEqual(len(set(zip(b.parents.tolist(), b.tokens.tolist()))), 32)
            self.assertEqual(b.tokens[shared + 1:26 + shared].tolist(), list(range(shared + 1, 26 + shared)))
        for change in (dict(tip_root_fallback=False), dict(gap=3.), dict(match=False),
                       dict(gap=float("nan"))):
            t = self._run_cpu_tip(base_depth=0, **(opts | change | dict(limit=2)))
            self.assertFalse(t.grafts)
        # Even when both gap gates are open a successful deep lookup wins.
        t = self._run_cpu_tip(tip_gap_thresh=0., **opts)
        self.assertEqual((t.stats["tip_hits_primary"], t.stats["tip_root_hits"]), (1, 0))
        # A real deep miss after a valid leaf query can still reach the root.
        t = self._run_cpu_tip(corrupt=15, tip_gap_thresh=0., base_depth=15, **opts)
        self.assertFalse(t.grafts)  # first six tokens already covered
        t = self._run_cpu_tip(corrupt=15, tip_gap_thresh=0., wrong_at=3, **opts)
        self.assertEqual(t.grafts, [(2, t.serial[3:7])])
        self.assertEqual(t.full, [[0, 1, 2, 28, 29, 30, 31]])

    def test_gpu_root_ring_search(self):
        key = [901, 902, 903, 904, 905, 906]
        for n in range(1, 7):
            for prefix in (0, 16381, 32766):
                hist = [43] * prefix + key[-n:] + [87, 88] + key
                ring = [-1] * df.HIST_CAP
                for j, tok in enumerate(hist):
                    ring[j % df.HIST_CAP] = tok
                for minimum in (3, 4, 5, 6):
                    score = df.cuda._tip31_score_cpu(ring, len(hist), [hist[-1]], minimum)
                    if n >= max(4, minimum):
                        self.assertEqual(score >> 32, n)
                        self.assertEqual(score & 0xffff, min(len(hist), df.HIST_CAP) - 9)
                    else:
                        self.assertEqual(score, 0)
        for size in range(1, 5):
            self.assertFalse(df.cuda._tip31_score_cpu([0] * df.HIST_CAP, size, [0]))

    def test_gpu_tip31_gates_and_terminal(self):
        for case in (dict(gap=4.875), dict(gap=float("nan")), dict(tip_gap_thresh=5.125),
                     dict(match=False), dict(room=16)):
            t = self._run_cpu_tip(use_gpu_tip31=True, limit=17, **case)
            self.assertFalse(t.grafts)
            self.assertEqual(t.full, [list(range(16))])
        t = self._run_cpu_tip(use_gpu_tip31=True, start=df.MAX_POSITION - 31, limit=100)
        self.assertEqual(t.widths, [1] * 31)  # M=32 itself exceeds the target's rotary guard.
        self.assertEqual(t.stats["finish_reason"], "capacity")
        for reason, case in (("length", dict(limit=18)), ("eos", dict(eos_at=17)),
                             ("capacity", dict(room=17))):
            t = self._run_cpu_tip(use_gpu_tip31=True, **case)
            self.assertEqual((t.stats["finish_reason"], t.stats["max_accepted"]), (reason, 32))
            self.assertEqual(t.partial, [list(range(17))])
        for limit in (0, 1):
            self.assertFalse(self._run_cpu_tip(use_gpu_tip31=True, limit=limit).widths)
        t = self._run_cpu_tip(use_gpu_tip31=True, long_ctx_threshold=65536, long_ctx_budget=13, limit=59)
        self.assertEqual(t.replays, [(32, 16), (13, 32), (13, 16)])
        t = self._run_cpu_tip(use_gpu_tip31=True, long_ctx_threshold=65536, long_ctx_budget=24, limit=57)
        self.assertEqual([len(reply) for _, reply in t.grafts], [16, 8])

    def _run_mock_cycle(self, mega, *, start=65504, capacity=262144, limit=114, eos_at=(),
                        budget=32, long_budget=16, skip_branch=False, switch=65536, recapture=False):
        """Record the real graph builder's operations, then replay them on CPU storage."""
        class Verifier(SimpleNamespace):
            @property
            def position(self):
                assert not self._position_dirty
                return self._position

        tip = budget >= 20
        dec = _cpu_decoder(budget, use_mega_graph=mega, use_gpu_tip31=tip, linear_only=not tip,
                           long_ctx_threshold=switch, long_ctx_budget=long_budget)
        spec = dec.spec_engine = Verifier(**vars(dec.spec_engine))
        b = dec.draft_engine.buf
        draft = dec.draft_engine = self._stub_engine(b)
        spec.max_seq_len = capacity
        spec._position, spec._position_dirty = start, False
        spec._pending, spec._pending_masks = 0, None
        spec.pos_buf = torch.tensor([start], dtype=df.INT)
        spec._tokens, spec._depth = torch.zeros_like(b.tokens), torch.zeros_like(b.depths)
        spec._ids, spec._hidden = torch.zeros_like(b.tokens), torch.arange(32)
        spec.ring, spec.packed = torch.arange(start - W, start).roll(start % W), []
        spec.graphs = {m: object() for m in dec._capture_widths}
        seed = 120000
        trace = SimpleNamespace(mega=[], draft=[], split=[], commits=[], waits=0, copies=0, stats={})
        recording = None
        ready = set()

        def enqueue(name, op):
            if recording is None:
                op()
            else:
                recording.append((name, op))

        class Graph:
            def replay(graph):
                for _, op in graph.ops:
                    op()

        @contextmanager
        def capture(graph, *, stream):
            nonlocal recording
            self.assertIsNone(recording)
            recording = graph.ops = []
            yield
            recording = None
            names = [name for name, _ in graph.ops]
            if "commit" in names:
                self.assertEqual(names[-8:], ["copy_", "copy_", "copy_", "verify", "match",
                                              "commit", "packet", "record"])
            else:
                self.assertEqual(names, ["draft"])

        class Event:
            def __init__(event, *, external):
                self.assertTrue(external)

            def record(event, stream):
                self.assertIsNotNone(recording)
                enqueue("record", lambda: ready.add(event))

            def synchronize(event):
                self.assertIn(event, ready)
                ready.remove(event)
                trace.waits += 1

        def intercept(method):
            original = getattr(torch.Tensor, method)

            def call(tensor, *args, **kwargs):
                packet = method == "copy_" and tensor is dec._host
                if packet:
                    self.assertIs(args[0], b.packet)
                    self.assertEqual(bool(kwargs.get("non_blocking")), recording is not None)

                def execute():
                    if packet:
                        trace.copies += 1
                    original(tensor, *args, **kwargs)
                enqueue("packet" if packet else method, execute)
                return tensor
            return call

        def launch(policy, dtype, graft, use_tip, *, inject_rows, **options):
            if recording is None:  # ordinary draft warm-up
                return
            active = policy[0]

            def propose():
                self.assertEqual(int(b.context), spec.position)
                self.assertEqual(int(b.anchor), seed + spec.position - start)
                self.assertEqual(inject_rows, 32 if int(b.count) > 16 else 16)
                trace.draft.append((active, inject_rows))
                parents = [-1, *range(active - 1)]
                b.tokens[:active] = torch.arange(active) + int(b.anchor)
                if skip_branch:
                    parents[2] = 0
                    b.tokens[1] = 99
                    b.tokens[2:active] -= 1
                masks, depths = _tree_layout(parents)
                b.parents[:active] = torch.tensor(parents)
                b.masks_i32[:active] = torch.tensor(masks, dtype=df.LONG).int()
                b.depths[:active] = torch.tensor(depths)
                b.tip_hit.zero_()
            enqueue("draft", propose)

        def verify(tokens, masks, depths):
            width = len(tokens)
            self.assertLessEqual(spec.position + width, df.MAX_POSITION)
            self.assertEqual(int(tokens[0]), seed + spec.position - start)
            if width > 1:
                active = trace.draft[-1][0]
                self.assertEqual(width, next(m for m in df.NATIVE_M if m >= active))
                self.assertEqual(tokens[:active].tolist(), b.tokens[:active].tolist())
                self.assertEqual(tokens[active:].tolist(), [0] * (width - active))
                self.assertEqual(((masks.long() & 0xffffffff).tolist(), depths.tolist()),
                                 _tree_layout(b.parents[:width].tolist()))
            return tokens + 1, spec._hidden[:width]

        def target_launch(m):
            def run():
                ids, _ = verify(spec._tokens[:m], spec._mask[:m], spec._depth[:m])
                spec._ids[:m] = ids
                trace.mega.append(trace.draft[-1])
            enqueue("verify", run)

        def verify_step(*args):
            trace.split.append(len(args[0]))
            spec._pending = len(args[0])
            return verify(*args)

        def match(preds, tokens, parents, taps, inject, slots, emitted, count, anchor, pos,
                  ctx, active, max_emit, history=None, cursor=None, stop=None):
            def run():
                _match_packet(b, preds, taps, active, max_emit)
                n = int(count)
                if stop is not None:
                    n = _clip_count(stop, int(pos), emitted[:n].tolist())
                if history is not None:
                    history[(int(cursor) + torch.arange(n)) % df.HIST_CAP] = emitted[:n].int()
                    cursor.add_(n)
            enqueue("match", run)

        def write(path):
            p = int(spec.pos_buf)
            self.assertEqual(p, spec.position)
            self.assertTrue(1 <= len(path) <= capacity - p)
            self.assertEqual(b.taps[:len(path), 0, 0].tolist(), path)
            self.assertEqual(spec.packed, list(range(seed, seed + p - start)))
            for i, slot in enumerate(path):
                token = seed + p - start + i
                if not trace.split or trace.split[-1] != 1:
                    self.assertEqual(int(b.tokens[slot]), token)
                spec.packed.append(token)
                spec.ring[(p + i) % W] = token
            spec.pos_buf.add_(len(path))
            trace.commits.append(path)

        def commit(ring, packed, pos_buf, slots, count, advance_pos, *, capacity):
            self.assertIs(ring, spec.ring)
            self.assertIs(packed, spec.packed)
            self.assertIs(pos_buf, spec.pos_buf)
            self.assertTrue(advance_pos)
            self.assertEqual(capacity, spec.max_seq_len)
            self.assertEqual(count.data_ptr(), dec._stop.data_ptr())
            self.assertIsNotNone(recording)
            enqueue("commit", lambda: write(slots[:int(count)].tolist()))

        def split_commit(path):
            self.assertTrue(spec._pending)
            write(path)
            spec._position += len(path)
            spec._pending = 0

        def split_gpu(slots, count, *, host_count):
            self.assertEqual(int(count), host_count)
            split_commit(slots[:host_count].tolist())

        draft._launch, spec._launch = launch, target_launch
        spec.verify_step, spec.commit_tree, spec.commit_tree_gpu = verify_step, split_commit, split_gpu
        backend = SimpleNamespace(muse_262k_cuda=SimpleNamespace(kv_commit_262k_gpu_b1=commit))
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, fast_muse_262k=backend))
            gpu = stack.enter_context(patch.object(df.torch, "cuda"))
            gpu.CUDAGraph.side_effect, gpu.Event.side_effect, gpu.graph.side_effect = Graph, Event, capture
            stack.enter_context(patch.object(df.cuda, "match_and_gather_taps", side_effect=match))
            for method in ("copy_", "fill_", "zero_"):
                stack.enter_context(patch.object(torch.Tensor, method, intercept(method)))
            dec.capture_graphs()
            variants = set(draft._graphs)
            self.assertEqual(set(dec._mega_graphs), variants if mega else set())
            dec.capture_graphs()
            self.assertEqual(gpu.CUDAGraph.call_count, len(variants) * (1 + int(mega)))
            if recapture:
                spec.graphs[dec.verify_m] = object()
                dec.capture_graphs()
                self.assertEqual(gpu.CUDAGraph.call_count, len(variants) * (1 + 2 * int(mega)))
            self.assertFalse(trace.commits or trace.copies or trace.draft)
            b.start.fill_(start)
            b.context.fill_(start)
            if tip:
                draft.seed_gpu_history([17] * min(start, df.HIST_CAP), seed)
            eos = frozenset(seed + offset for offset in eos_at)
            trace.out, cycles, trace.reason = dec._decode(seed, limit, eos, stats=trace.stats)
            gpu.init.assert_not_called()
            gpu._lazy_init.assert_not_called()
        self.assertEqual(trace.waits, len(trace.mega))
        self.assertFalse(ready)
        self.assertEqual(cycles, len(trace.split) + len(trace.mega))
        self.assertEqual((trace.copies, len(trace.commits)), (cycles, cycles))
        n = min(limit - 1, capacity - start, df.MAX_POSITION - start, min(eos_at, default=limit))
        self.assertEqual(trace.out, list(range(seed, seed + n + 1)))
        self.assertEqual(spec.packed, trace.out[:-1])
        self.assertEqual(spec._pending, 0)
        self.assertIsNone(spec._pending_masks)
        self.assertEqual((spec.position, int(spec.pos_buf), int(b.context)), (start + n,) * 3)
        self.assertEqual((int(b.anchor), int(b.count)), (trace.out[-1], len(trace.commits[-1]) if cycles else 0))
        self.assertEqual(int(b.start), spec.position - int(b.count))
        if tip:
            h = min(df.HIST_CAP, start + 1)
            self.assertEqual(int(b.hist_len), h + n)
            self.assertEqual(b.hist_tokens[(h + torch.arange(n)) % df.HIST_CAP].tolist(), trace.out[1:])
        trace.state = (spec.position, int(spec.pos_buf), int(b.context), int(b.count), int(b.anchor),
                       spec.ring.tolist(), b.history.tolist() if tip else None)
        return trace

    def test_mega_graph_parity(self):
        cases = [
            ("length", dict(recapture=True)), ("length", dict(skip_branch=True, limit=103)),
            ("length", dict(budget=16, limit=53)), ("length", dict(budget=13, limit=42)),
            ("length", dict(long_budget=13, limit=99)), ("length", dict(limit=1)),
            ("length", dict(start=W - 1, limit=4)), ("length", dict(limit=33)),
            ("eos", dict(eos_at=(0,))), ("eos", dict(eos_at=(1, 6, 12))),
            ("eos", dict(eos_at=(17,))), ("eos", dict(eos_at=(32,))),
            ("eos", dict(eos_at=(37,), budget=16)), ("eos", dict(eos_at=(57,), skip_branch=True)),
            ("capacity", dict(start=262144)), ("capacity", dict(start=262143)),
            ("capacity", dict(start=262144 - 17, switch=None)),
            ("capacity", dict(start=262144 - 32, switch=None)),
            ("capacity", dict(start=262144 - 45, switch=None)),
            ("capacity", dict(start=df.MAX_POSITION - 31, capacity=df.MAX_POSITION, switch=None)),
            ("length", dict(eos_at=tuple(range(200, 240)), limit=64)),
            ("eos", dict(eos_at=(*range(200, 240), 31), limit=64)),
        ]
        total = replays = 0
        variants = set()
        for reason, case in cases:
            with self.subTest(case=case):
                ref = self._run_mock_cycle(False, **case)
                got = self._run_mock_cycle(True, **case)
                self.assertEqual(got.reason, reason)
                for key in ("out", "stats", "commits", "reason", "state", "copies", "draft"):
                    self.assertEqual(getattr(got, key), getattr(ref, key), key)
                if case.get("recapture"):
                    self.assertEqual(got.mega, [(32, 16), (16, 32), (16, 16), (16, 16),
                                                (16, 16), (16, 16), (16, 16)])
                if case.get("start") == 262144 - 45:
                    self.assertEqual((got.mega, got.split), ([(32, 16)], [32]))
                if case.get("start") == 262144 - 32:
                    self.assertEqual((got.mega, got.split), ([(32, 16)], []))
                if case.get("eos_at") == (17,):
                    self.assertEqual(got.mega, [(32, 16)])
                    self.assertEqual(got.stats["max_accepted"], 32)
                if len(case.get("eos_at", ())) > 32:
                    self.assertFalse(got.split)
                total += len(got.out)
                replays += len(got.mega)
                variants.update(got.mega)
        self.assertTrue({(32, 16), (32, 32), (16, 16), (16, 32)} <= variants)
        REPORT["mega_graph_mock"] = dict(cases=len(cases), tokens=total, replays=replays,
                                         variants=sorted(variants), mismatches=0)

    def test_stop_packet_reuse(self):
        dec = _cpu_decoder(32, use_gpu_tip31=True)
        self.assertTrue(dec.use_mega_graph)
        addr = dec._stop.data_ptr()
        sequence = [77, V - 1, 0, 31, 32, 95, 200001, 63]
        for end, ids, want in ((108, (), 8), (105, (0, 200001), 3), (108, range(64), 3),
                               (107, (*range(100, 145), V - 1), 2), (104, (95,), 4),
                               (108, (-1, V, 31), 4), (108, (200001,), 7)):
            stop = dec._prepare_stop(end, ids)
            self.assertEqual(stop.data_ptr(), addr)
            self.assertEqual(_clip_count(stop, 100, sequence), want)
            self.assertEqual(int(dec._prepare_stop(end, ids)[0]), want)  # no re-upload

    def test_gpu_tip31_graph_cache(self):
        for case in (dict(budget=19), dict(budget=32, dtype=torch.uint16),
                     dict(budget=32, tip_max_len=17), dict(budget=32, tip_gap_thresh=float("inf"))):
            with self.assertRaises(ValueError):
                _cpu_decoder(use_gpu_tip31=True, **case)
        b = df._Scratch("cpu", 16)
        draft = self._stub_engine(b)
        draft.use_gpu_tip31 = True
        draft._launch = Mock()
        with patch.object(df.torch, "cuda") as backend:
            backend.CUDAGraph.side_effect = lambda: Mock()
            options = dict(tip_max_candidates=2, tip_gap_thresh=4.5, tip_max_len=12)
            original = draft.capture_graph(32, **options)
            query, hist = b.tip_query, b.history
            b.enable_tip()
            self.assertIs(original, draft.capture_graph(32, **options))
            self.assertIs(b.tip_query, query)
            self.assertEqual(backend.CUDAGraph.call_count, 2)
            for i, change in enumerate((dict(tip_max_len=13), dict(tip_gap_thresh=6.),
                                        dict(max_seq_len=65536), dict(tip_max_candidates=1),
                                        dict(tip_max_candidates=4), dict(tip_min_match=4),
                                        dict(tip_min_match_low_gap=5), dict(tip_high_gap=6.),
                                        dict(tip_protect_slots=20), dict(tip_full_gap=7.),
                                        dict(tip_root_fallback=True), dict(tip_root_gap=4.),
                                        dict(use_gpu_tip31=False, use_tip_graft=True)), 2):
                options.update(change)
                draft.capture_graph(32, **options)
                self.assertEqual(backend.CUDAGraph.call_count, i * 2)
                self.assertIs(b.history, hist)
            with patch.object(df, "cuda") as kernels:
                draft.match_and_gather_taps(None, None)
                self.assertEqual(kernels.match_and_gather_taps.call_args.args[-2:], (32, 32))
            backend.init.assert_not_called()
            backend._lazy_init.assert_not_called()

    def test_multi_tip_serial_greedy(self):
        options = dict(tau_high_conf=1.25, max_branch=6, tip_min_depth=12,
                       tip_max_candidates=2, tip_max_len=19)
        cases = []
        for depth in range(12, 16):
            for secondary in (False, True):
                node = depth + int(secondary)
                accepted = 32 - int(secondary)
                t = self._run_cpu_tip(base_depth=depth, competing=secondary, limit=accepted + 1, **options)
                self.assertEqual(t.stats["max_accepted"], accepted)
                self.assertEqual(t.stats["tip_hits_primary"], int(not secondary))
                self.assertEqual(t.stats["tip_hits_secondary"], int(secondary))
                self.assertEqual(t.grafts, [(node, t.serial[depth + 1:accepted])])
                self.assertEqual(t.full, [[*range(depth), *range(node, 32)]])
                cases.append(dict(depth=depth, secondary=secondary, accepted=accepted))
        # Inject a wrong suffix and let M=1 correct it, then continue through
        # a second successful lookup and a clipped final commit.
        t = self._run_cpu_tip(base_depth=12, competing=True, corrupt=18, limit=62, **options)
        self.assertEqual(len(t.full[0]), 18)
        self.assertEqual(t.grafts[0][1][5], 90000)
        self.assertEqual(t.stats["tip_hits_primary"], 0)
        self.assertEqual(t.stats["tip_hits_secondary"], len(t.grafts))
        self.assertGreater(len(t.grafts), 1)
        for extra in (dict(gap=4.), dict(match=False), dict(limit=0), dict(limit=1)):
            t = self._run_cpu_tip(base_depth=12, competing=True, **extra, **options)
            self.assertEqual((t.stats["tip_hits_primary"], t.stats["tip_hits_secondary"]), (0, 0))
            self.assertFalse(t.grafts)
        REPORT["multi_tip_serial_greedy"] = dict(cases=cases, mismatches=0)

    def test_tip_terminal_commit(self):
        t = self._run_cpu_tip(use_ngram_graft=True)
        self.assertEqual(t.widths, [32])
        self.assertEqual(t.full, [list(range(32))])
        self.assertEqual(t.partial, [])
        self.assertEqual(t.roots, [t.serial[1:7]])
        self.assertEqual(t.grafts, [(15, t.serial[16:32])])
        self.assertEqual((t.stats["over16_cycles"], t.stats["max_accepted"]), (1, 32))
        for n in (17, 23, 31):
            for reason, options in (("length", dict(limit=n + 1)), ("eos", dict(eos_at=n)),
                                    ("capacity", dict(room=n))):
                t = self._run_cpu_tip(**options)
                self.assertEqual(t.stats["finish_reason"], reason)
                self.assertEqual(t.full, [])
                self.assertEqual(t.partial, [list(range(n))])
                self.assertEqual((t.stats["over16_cycles"], t.stats["max_accepted"]), (1, 32))
        # A wrong suffix token is replaced by the target's correction and
        # never injected or added to the committed history.
        t = self._run_cpu_tip(corrupt=22, limit=55)
        self.assertEqual(t.full, [list(range(22)), list(range(32))])
        self.assertEqual(t.injections, [(32, 0), (32, 22)])
        self.assertEqual(t.grafts[0][1][6], 90000)
        self.assertEqual(t.stats["over16_cycles"], 2)
        t = self._run_cpu_tip(tip_max_len=4, limit=21)
        self.assertEqual(t.full, [[*range(16), 28, 29, 30, 31]])
        self.assertEqual(t.stats["max_accepted"], 20)
        t = self._run_cpu_tip(budget=20, limit=21)
        self.assertEqual((t.widths, t.full), ([24], [list(range(20))]))
        self.assertEqual(t.grafts, [(15, t.serial[16:20])])

    def test_tip_gates_and_position(self):
        dec = _cpu_decoder(32, use_tip_graft=True)
        matcher = Mock()
        b = dec.draft_engine.buf
        for node, gap in ((-1, 10.), (31, 10.), (15, 4.99), (15, float("nan"))):
            b.tip_query.view(df.INT)[32] = node
            b.tip_query.view(torch.float32)[33] = gap
            self.assertFalse(dec._try_tip(matcher, 32))
        matcher.match_after.assert_not_called()
        for options in (dict(gap=4.875), dict(tip_gap_thresh=5.125), dict(match=False),
                        dict(use_tip_graft=False), dict(room=16)):
            t = self._run_cpu_tip(limit=17, **options)
            self.assertEqual(t.grafts, [])
            self.assertEqual(t.full, [list(range(16))])
            self.assertEqual((t.stats["over16_cycles"], t.stats["max_accepted"]), (0, 16))
        t = self._run_cpu_tip(start=df.MAX_POSITION - 32)
        self.assertEqual(t.full, [list(range(32))])
        t = self._run_cpu_tip(start=df.MAX_POSITION - 31, limit=100)
        self.assertEqual(t.grafts, [])
        self.assertEqual(t.widths, [1] * 31)
        self.assertEqual(t.stats["finish_reason"], "capacity")
        for limit in (0, 1):
            t = self._run_cpu_tip(limit=limit)
            self.assertEqual((t.stats["over16_cycles"], t.stats["max_accepted"]), (0, 0))

    def test_long_ctx_switch(self):
        t = self._run_cpu_tip(long_ctx_threshold=65536, limit=81)
        self.assertEqual(t.widths, [32, 16, 16, 16])
        self.assertEqual(t.injections, [(32, 0), (16, 32), (16, 16), (16, 16)])
        self.assertEqual(len(t.grafts), 1)
        self.assertEqual((t.stats["over16_cycles"], t.stats["max_accepted"]), (1, 32))
        t.dec.spec_engine.capture_graphs.assert_called_once_with((1, 16, 32))
        t.dec.draft_engine.capture_graph.assert_called_once_with(
            32, 2., 8, False, mask_dtype=df.INT, max_graft=0, use_tip_graft=True, long_ctx_budget=16)
        REPORT["cpu_tip_adaptive_greedy"] = dict(widths=t.widths, injections=t.injections,
                                                 generated_tokens=len(t.out), mismatches=0)
        t = self._run_cpu_tip(start=65536, long_ctx_threshold=65536)
        self.assertEqual(t.widths, [16, 16])
        self.assertEqual(t.grafts, [])
        t = self._run_cpu_tip(long_ctx_threshold=65536, long_ctx_budget=13, limit=59)
        self.assertEqual(t.injections, [(32, 0), (13, 32), (13, 13)])
        self.assertEqual(t.widths, [32, 16, 16])
        t = self._run_cpu_tip(long_ctx_threshold=65536, long_ctx_budget=24, limit=57)
        self.assertEqual(t.widths, [32, 24])
        self.assertEqual([len(suffix) for _, suffix in t.grafts], [16, 8])
        t = self._run_cpu_tip(use_tip_graft=False, long_ctx_threshold=65536)
        self.assertEqual(t.widths, [32, 16])
        t = self._run_cpu_tip(long_ctx_threshold=1, long_ctx_budget=32)
        self.assertEqual(t.widths, [32])
        t.dec.spec_engine.capture_graphs.assert_called_once_with((1, 32))

    def test_decoder_commit(self):
        # Verify the real decoder's readback, pending-token and truncation logic
        # with non-linear accepted slots. Stand-ins never invoke a CUDA API.
        dec = _cpu_decoder(5, torch.uint16, (1, 12, 16))
        spec, draft = dec.spec_engine, dec.draft_engine
        b = draft.buf
        b.parents[:5] = torch.tensor([-1, 0, 0, 2, 3])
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

        spec.verify_step, spec.commit_tree = verify, commit
        draft.inject_and_draft = propose
        draft.match_and_gather_taps = lambda *args: _match_packet(b, *args)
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
                  test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  engine_sha256=hashlib.sha256((HERE / "dflash2_engine.py").read_bytes()).hexdigest())
    (HERE / "cpu_validation.json").write_text(json.dumps(REPORT, indent=2) + "\n", encoding="utf-8")
    print("match_after on 262144 tokens (us)", json.dumps(REPORT["match_after_us_262144_prompt"]))
    print("CPU serial comparison", json.dumps(REPORT["cpu_tip_adaptive_greedy"]))
    print("GPU tip31 CPU search", json.dumps(REPORT["gpu_tip31_search"]))
    print("GPU tip31 CPU mock", json.dumps(REPORT["gpu_tip31_mock"]))
    print("Mega vs split CPU mock", json.dumps(REPORT["mega_graph_mock"]))
    print(f"CPU only, CUDA initialized = {torch.cuda.is_initialized()}. "
          f"Draft tensors = {REPORT['persistent_bytes']:,} bytes ({REPORT['persistent_gib']:.6f} GiB).")

