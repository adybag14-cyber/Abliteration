"""Bounded prefill using the checkpoint's batched W4A8 projections.

Long chunks stream KV tiles shared by all 16 queries of a KV head. Short
continuations can evaluate the same Global KV partitions in parallel.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from muse_w4a8_engine import rms_norm_fp32, rotate_half_rope
from . import muse_262k_cuda as cuda
from .layout import STAGE, WINDOW

SDPA_LIMIT = 3072
SDPA_BLOCK = 1024
BM_TOK, BLOCK_N, WARPS, STAGES = 4, 64, 8, 2
SPLITS = 16


@triton.jit
def _unpack(codes, meta, row, valid, BN: tl.constexpr):
    # Load each packed byte once and broadcast each pair of FP16 parameters
    # over its group of 32 components. The even component is the low nibble.
    word = tl.load(codes + row[:, None] * 64 + tl.arange(0, 64)[None, :],
                   mask=valid[:, None], other=0)
    group = row[:, None] * 8 + tl.arange(0, 4)[None, :]
    scale = tl.load(meta + group, mask=valid[:, None], other=0.).to(tl.float32)
    off = tl.load(meta + group + 4, mask=valid[:, None], other=0.).to(tl.float32)
    x = tl.reshape(tl.join(word & 15, word >> 4), (BN, 4, 32)).to(tl.float32)
    return tl.reshape(((x + off[:, :, None]) * scale[:, :, None]).to(tl.bfloat16), (BN, 128))


@triton.jit
def _accumulate(q, k, v, top, mass, accum, distance, valid, GLOBAL: tl.constexpr):
    live = (distance >= 0) & valid[None, :]
    if not GLOBAL:
        live = live & (distance < 2048)
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * 0.08838834764831845
    scores = tl.where(live, scores, -float("inf"))
    new_top = tl.maximum(top, tl.max(scores, 1))
    # A partial tile may be entirely masked. Keep its state (-inf, 0, 0)
    # without ever evaluating -inf - -inf.
    origin = tl.where(new_top == -float("inf"), 0., new_top)
    alpha = tl.exp(top - origin)
    prob = tl.exp(scores - origin[:, None])
    mass = mass * alpha + tl.sum(prob, 1)
    accum = tl.dot(prob.to(tl.bfloat16), v, accum * alpha[:, None], out_dtype=tl.float32)
    return new_top, mass, accum


@triton.jit
def _queries(Q, start, size, kv, BM_TOK: tl.constexpr):
    # Align tiles in absolute token space so a cache hit never changes the
    # SWA lower bound or the Global partition boundaries for a query.
    begin = tl.program_id(0) * BM_TOK - start % BM_TOK
    r = tl.arange(0, BM_TOK * 16)
    q_tok = begin + r // 16
    row = q_tok * 32 + kv * 16 + r % 16
    live = (q_tok >= 0) & (q_tok < size)
    q = tl.load(Q + row[:, None] * 128 + tl.arange(0, 128)[None, :], live[:, None], 0.)
    limit = start + tl.minimum(size, begin + BM_TOK)
    return q, row, live, start + q_tok, start + begin, limit


@triton.jit
def _global_partial(q, K, V, KC, KM, VC, VM, kv, pitch, window, pos, limit, split,
                    SPLITS: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    # Divide whole tiles, never individual keys. BM_TOK divides BN, so the
    # final (possibly short) query tile has the same partitions when extended.
    tiles = tl.cdiv(limit, BN)
    lo = (tiles * split // SPLITS) * BN
    hi = tl.minimum(limit, (tiles * (split + 1) // SPLITS) * BN)
    dim = tl.arange(0, 128)
    top = tl.full([BM], -float("inf"), tl.float32)
    mass = tl.zeros([BM], tl.float32)
    accum = tl.zeros([BM, 128], tl.float32)
    bf_end = tl.minimum(window, hi)
    for base in tl.range(lo, bf_end, BN, num_stages=2):
        t = base + tl.arange(0, BN)
        valid = t < bf_end
        ix = (kv * (window + 32) + t)[:, None] * 128 + dim[None, :]
        k = tl.load(K + ix, valid[:, None], 0.)
        v = tl.load(V + ix, valid[:, None], 0.)
        top, mass, accum = _accumulate(q, k, v, top, mass, accum,
                                      pos[:, None] - t[None, :], valid, True)
    for base in tl.range(tl.maximum(lo, window), hi, BN, num_stages=2):
        t = base + tl.arange(0, BN)
        valid = t < hi
        row = kv * pitch + (t - window)
        k = _unpack(KC, KM, row, valid, BN)
        v = _unpack(VC, VM, row, valid, BN)
        top, mass, accum = _accumulate(q, k, v, top, mass, accum,
                                      pos[:, None] - t[None, :], valid, True)
    return top, mass, accum


@triton.jit
def _merge_partial(top, mass, accum, part_top, part_mass, part_accum):
    new_top = tl.maximum(top, part_top)
    origin = tl.where(new_top == -float("inf"), 0., new_top)
    a = tl.exp(top - origin)
    b = tl.exp(part_top - origin)
    # Fix which term is rounded first in both the loop and the unrolled merge.
    mass = tl.fma(mass, a, part_mass * b)
    accum = tl.fma(accum, a[:, None], part_accum * b[:, None])
    return new_top, mass, accum


@triton.jit(do_not_specialize=["start", "size", "pitch", "window"],
            do_not_specialize_on_alignment=["start", "size", "pitch", "window"])
def _prefill_attention_gqa16(Q, K, V, KC, KM, VC, VM, Y, start, size, pitch, window,
                             GLOBAL: tl.constexpr, BM_TOK: tl.constexpr, BN: tl.constexpr,
                             SPLITS: tl.constexpr):
    BM: tl.constexpr = BM_TOK * 16
    kv = tl.program_id(1)
    q, row, live, pos, begin, limit = _queries(Q, start, size, kv, BM_TOK)
    dim = tl.arange(0, 128)
    top = tl.full([BM], -float("inf"), tl.float32)
    mass = tl.zeros([BM], tl.float32)
    accum = tl.zeros([BM, 128], tl.float32)
    if GLOBAL:
        # Same FP32 merge order as the parallel path. Starting each part
        # with a fresh maximum also makes BF16 probability rounding identical.
        for split in tl.range(0, SPLITS, num_stages=1):
            hi, z, num = _global_partial(q, K, V, KC, KM, VC, VM, kv, pitch, window,
                                         pos, limit, split, SPLITS, BM, BN)
            top, mass, accum = _merge_partial(top, mass, accum, hi, z, num)
    else:
        lower = tl.maximum(0, begin + 1 - 2048)
        for base in tl.range(lower, limit, BN, num_stages=2):
            t = base + tl.arange(0, BN)
            valid = t < limit
            ring = (kv * pitch + (t & 2047)) * 128
            chunk = (kv * size + t - start) * 128
            # Select the source before loading. The ring still holds the
            # previous chunk, including every slot the current chunk replaces.
            prev = t < start
            kp = tl.where(prev, KC + ring, K + chunk)
            vp = tl.where(prev, VC + ring, V + chunk)
            k = tl.load(kp[:, None] + dim[None, :], valid[:, None], 0.)
            v = tl.load(vp[:, None] + dim[None, :], valid[:, None], 0.)
            top, mass, accum = _accumulate(q, k, v, top, mass, accum,
                                          pos[:, None] - t[None, :], valid, False)
    out = accum / tl.where(mass > 0., mass, 1.)[:, None]
    tl.store(Y + row[:, None] * 128 + dim[None, :], out, live[:, None])


@triton.jit(do_not_specialize=["start", "size", "pitch", "window"],
            do_not_specialize_on_alignment=["start", "size", "pitch", "window"])
def _prefill_attention_gqa16_splitk(Q, K, V, KC, KM, VC, VM, Parts, start, size, pitch, window,
                                    BM_TOK: tl.constexpr, BN: tl.constexpr, SPLITS: tl.constexpr):
    kv = tl.program_id(1)
    split = tl.program_id(2)
    q, row, live, pos, _, limit = _queries(Q, start, size, kv, BM_TOK)
    top, mass, accum = _global_partial(q, K, V, KC, KM, VC, VM, kv, pitch, window,
                                      pos, limit, split, SPLITS, BM_TOK * 16, BN)
    # Two padding floats keep each 128-wide numerator 16-byte aligned.
    dst = Parts + (row * SPLITS + split) * 132
    tl.store(dst[:, None] + tl.arange(0, 128)[None, :], accum, live[:, None])
    tl.store(dst + 128, top, live)
    tl.store(dst + 129, mass, live)


@triton.jit
def _merge_gqa16_splitk(Parts, Y, SPLITS: tl.constexpr):
    row = tl.program_id(0) + tl.arange(0, 1)
    dim = tl.arange(0, 128)
    top = tl.full([1], -float("inf"), tl.float32)
    mass = tl.zeros([1], tl.float32)
    accum = tl.zeros([1, 128], tl.float32)
    for split in tl.static_range(SPLITS):
        src = Parts + (row * SPLITS + split) * 132
        num = tl.load(src[:, None] + dim[None, :])
        top, mass, accum = _merge_partial(top, mass, accum, tl.load(src + 128),
                                         tl.load(src + 129), num)
    out = accum / tl.where(mass > 0., mass, 1.)[:, None]
    tl.store(Y + row[:, None] * 128 + dim[None, :], out)


def stream(q, k, v, bank, start):
    """Q is [T,32,128]. Chunk K/V are [2,T,128], already rotated for SWA."""
    n = q.size(0)
    packed = len(bank) == 6
    window = 0
    if packed:
        k, v, kc, km, vc, vm = bank
        window = k.size(1) - STAGE
    else:
        kc, km, vc, vm = bank[0], bank[0], bank[1], bank[1]
    y = torch.empty_like(q, memory_format=torch.contiguous_format)
    grid = (triton.cdiv(n + start % BM_TOK, BM_TOK), 2)
    inputs = (q.contiguous(), k, v, kc, km, vc, vm)
    bounds = (start, n, kc.size(1), window)
    if packed and n <= 128 and start + n > 4096:
        parts = torch.empty((n * 32, SPLITS, 132), device=q.device, dtype=torch.float32)
        _prefill_attention_gqa16_splitk[(*grid, SPLITS)](
            *inputs, parts, *bounds, BM_TOK, BLOCK_N, SPLITS, num_warps=WARPS, num_stages=STAGES)
        _merge_gqa16_splitk[(n * 32,)](parts, y, SPLITS, num_warps=1)
    else:
        _prefill_attention_gqa16[grid](
            *inputs, y, *bounds, packed, BM_TOK, BLOCK_N, SPLITS, num_warps=WARPS, num_stages=STAGES)
    return y


def gather(bank, start, end, pos=None, mask=None, depths=None, row=0):
    k = torch.empty((2, end - start, 128), dtype=torch.bfloat16, device=bank[0].device)
    v = torch.empty_like(k)
    cuda.gather_262k_b1(bank, start, end if pos is None else pos, k, v, mask, depths, row)
    return k, v


def _project(proj, x):
    # M=1 selects the model's decode GEMV, which sums groups in a different
    # order. Keep a singleton on the same batched W4A8 path as a longer prompt.
    if x.size(1) == 1:
        return proj.forward(x.expand(-1, 2, -1))[:, :1]
    return proj.forward(x)


def _sdpa_blocks(start, end, device):
    # Use the same absolute SDPA boundaries and causal vs masked backend as
    # full 1024-token chunks, even when a suffix starts inside one of them.
    blocks = []
    for base in range(start // SDPA_BLOCK * SDPA_BLOCK, min(end, SDPA_LIMIT), SDPA_BLOCK):
        masks = (None, None)
        if base:
            pos = torch.arange(base, base + SDPA_BLOCK, device=device)
            delta = pos[:, None] - torch.arange(base + SDPA_BLOCK, device=device)[None, :]
            causal = (delta >= 0)[None, None]
            masks = (causal & (delta < WINDOW)[None, None], causal)
        blocks.append((base, masks))
    return blocks


def _short_attention(layer, bank, q, k, v, start, blocks):
    n = q.size(1)
    if layer.is_global:
        keys, values = gather(bank, 0, start + n)
    elif start:
        old_k, old_v = gather(bank, 0, start)
        keys, values = torch.cat((old_k, k), 1), torch.cat((old_v, v), 1)
    else:
        keys, values = k, v
    outputs = []
    for base, masks in blocks:
        end = base + SDPA_BLOCK
        first, last = max(base, start), min(end, start + n)
        query = q[:, first-start:last-start]
        key, value = keys[:, :end].contiguous(), values[:, :end].contiguous()
        # Only the attention operands need padding. No cached token is
        # projected again and padded keys are always to the right of live Q.
        if first > base or last < end:
            query = F.pad(query, (0, 0, 0, 0, first - base, end - last))
        if last < end:
            key = F.pad(key, (0, 0, 0, end - last))
            value = F.pad(value, (0, 0, 0, end - last))
        y = F.scaled_dot_product_attention(
            query.transpose(1, 2), key[None], value[None], attn_mask=masks[int(layer.is_global)],
            is_causal=base == 0, enable_gqa=True, scale=layer.attn_scale)
        outputs.append(y.transpose(1, 2)[0, first-base:last-base].contiguous())
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs)


def _attend(layer, bank, h, start, cos, sin, blocks):
    n = h.shape[1]
    raw = _project(layer.qkvg_proj, h)
    q, k, v, og = raw.split((4096, 256, 256, 4096), -1)
    q = (rms_norm_fp32(q.view(1, n, 32, 128), None, 1e-5).float() * layer.q_scale).bfloat16()
    k = rms_norm_fp32(k.view(1, n, 2, 128), None, 1e-5).transpose(1, 2)
    v = v.view(n, 2, 128).transpose(0, 1).contiguous()
    if layer.is_global:
        k = k[0].contiguous()
        cuda.prefill_write_q4_kv_b1(bank, start, k, v)
    else:
        q = rotate_half_rope(q, cos.transpose(1, 2), sin.transpose(1, 2))
        k = rotate_half_rope(k, cos, sin)[0].contiguous()

    if not blocks:
        y = stream(q[0], k, v, bank, start)
    else:
        cut = min(n, SDPA_LIMIT - start)
        y = _short_attention(layer, bank, q[:, :cut], k[:, :cut], v[:, :cut], start, blocks)
        if cut < n:
            # A chunk crossing the backend boundary still uses the original
            # ring for its first queries. Commit that portion before streaming.
            if not layer.is_global:
                cuda.prefill_write_q4_kv_b1(bank, start, k[:, :cut].contiguous(), v[:, :cut].contiguous())
                k, v = k[:, cut:].contiguous(), v[:, cut:].contiguous()
            start += cut
            y = torch.cat((y, stream(q[0, cut:], k, v, bank, start)))
    if not layer.is_global:
        # The old ring is still needed by the earliest queries of this chunk.
        cuda.prefill_write_q4_kv_b1(bank, start, k, v)
    gated = (torch.sigmoid(og.float()) * y.reshape(1, n, 4096).float()).bfloat16()
    return _project(layer.o_proj, gated)


def run_chunk(engine, banks, tokens, start, taps, *, tap_slice=None):
    """Copy the last residual to [D] or a chunk-local slice to [length,D] views."""
    n = tokens.size(1)
    if tap_slice is not None:
        if not (0 <= tap_slice.start < tap_slice.stop <= n and tap_slice.step in (None, 1)):
            raise ValueError("Expected a nonempty contiguous tap slice within the chunk")
        if any(dst.ndim != 2 or dst.size(0) != tap_slice.stop - tap_slice.start for dst in taps.values()):
            raise ValueError("Tap destination length must match the requested slice")
    x = engine.embed(tokens)
    pos = torch.arange(start, start + n, device=x.device)
    cos, sin = engine._make_rope(pos[None])
    blocks = _sdpa_blocks(start, start + n, x.device)
    for i, (layer, bank) in enumerate(zip(engine.layers, banks, strict=True)):
        h = rms_norm_fp32(x, layer.input_layernorm, 1e-5)
        y = _attend(layer, bank, h, start, cos, sin, blocks)
        x = x + rms_norm_fp32(y, layer.post_attention_layernorm, 1e-8)
        del h, y
        h = rms_norm_fp32(x, layer.pre_feedforward_layernorm, 1e-5)
        gate, up = _project(layer.gate_up_proj, h).chunk(2, dim=-1)
        gate = gate.float()
        act = ((gate * torch.sigmoid(gate)) * up.float()).bfloat16()
        del h, gate, up
        y = _project(layer.down_proj, act)
        del act
        x = x + rms_norm_fp32(y, layer.post_feedforward_layernorm, 1e-8)
        del y
        if i in taps:
            taps[i].copy_(x[0, -1 if tap_slice is None else tap_slice])
    return x[:, -1:].contiguous()
