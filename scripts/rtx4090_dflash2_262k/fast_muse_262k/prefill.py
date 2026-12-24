"""Bounded prefill using the checkpoint's batched W4A8 projections.

All CUDA chunks stream KV tiles shared by all 16 queries of a KV head.
Short continuations can evaluate the same Global KV partitions in parallel.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from muse_w4a8_engine import _int8_codes, _int8_scale, rms_norm_fp32, rotate_half_rope
from . import muse_262k_cuda as cuda
from .layout import DIM, FFN, STAGE, WINDOW

SDPA_LIMIT = 3072  # Scratch bound imported by verify_step_sdpa.
PREFILL_SDPA_LIMIT = 0
BM_TOK, BLOCK_N, WARPS, STAGES = 4, 64, 8, 2
SPLITS = 16
ACT_BLOCK, ACT_WARPS, NORM_WARPS = 512, 2, 16
GATE_WARPS = 8
SWIGLU_BLOCK, SWIGLU_WARPS = 1024, 4


@triton.jit
def _store_quant_block(v, inv_scale, Codes, AG, row, base, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(WIDTH % 256 == 0 and BLOCK % 256 == 0)
    q = _int8_codes(v, inv_scale)
    col = base + tl.arange(0, BLOCK)
    # Match the BF16 loads' eight contiguous lanes per thread. A 16-byte
    # INT8 store would otherwise change the FP32 RMS reduction order.
    dst = tl.max_contiguous(Codes + row * WIDTH + col, 8)
    tl.store(dst, q.to(tl.int8), col < WIDTH)
    sums = tl.sum(tl.reshape(q, (BLOCK // 256, 256)), 1)
    group = base // 256 + tl.arange(0, BLOCK // 256)
    tl.store(AG + row * (WIDTH // 256) + group, sums, group < WIDTH // 256)


@triton.jit
def _quant_row_bf16(h, Codes, Scales, AG, row, WIDTH: tl.constexpr):
    # h already carries the BF16 rounding of the unfused epilogue. Its
    # padded lanes are zero, and the scale must round to FP16 before reuse.
    v = h.to(tl.float32)
    scale = _int8_scale(tl.max(tl.abs(v), 0))
    tl.store(Scales + row, scale)
    _store_quant_block(v, 1.0 / scale.to(tl.float32), Codes, AG, row, 0, WIDTH,
                       triton.next_power_of_2(WIDTH))


@triton.jit
def _swiglu_block_bf16(GU, row, base, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    col = base + tl.arange(0, BLOCK)
    ptr = GU + row * (2 * WIDTH) + col
    g = tl.load(ptr, col < WIDTH, 0.).to(tl.float32)
    u = tl.load(ptr + WIDTH, col < WIDTH, 0.).to(tl.float32)
    return ((g * tl.sigmoid(g)) * u).to(tl.bfloat16)


@triton.jit
def _swiglu_bf16_kernel(GU, Out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    tl.static_assert(WIDTH % BLOCK == 0)
    row = tl.program_id(1)
    base = tl.program_id(0) * BLOCK
    h = _swiglu_block_bf16(GU, row, base, WIDTH, BLOCK)
    tl.store(Out + row * WIDTH + base + tl.arange(0, BLOCK), h)


@triton.jit
def _swiglu_quant_bf16_kernel(GU, Codes, Scales, AG, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    # Reduce once per row, then recompute a tile at a time. The last tile
    # contains just two real groups at width 19968.
    maxima = tl.zeros((BLOCK,), tl.float32)
    for base in tl.range(0, WIDTH, BLOCK, num_stages=1):
        h = _swiglu_block_bf16(GU, row, base, WIDTH, BLOCK)
        maxima = tl.maximum(maxima, tl.abs(h.to(tl.float32)))
    scale = _int8_scale(tl.max(maxima, 0))
    tl.store(Scales + row, scale)
    inv_scale = 1.0 / scale.to(tl.float32)
    for base in tl.range(0, WIDTH, BLOCK, num_stages=1):
        h = _swiglu_block_bf16(GU, row, base, WIDTH, BLOCK)
        _store_quant_block(h.to(tl.float32), inv_scale, Codes, AG, row, base, WIDTH, BLOCK)


@triton.jit
def _weighted_rms(x, W, col, D: tl.constexpr, EPS: tl.constexpr):
    # Padded lanes contribute zero to the sum, never to the divisor.
    mean = tl.div_rn(tl.sum(x * x, 0), D * 1.0)
    w = tl.load(W + col, col < D, 0.).to(tl.float32)
    return ((x * tl.rsqrt(mean + EPS)) * w).to(tl.bfloat16)


@triton.jit
def _rms_norm_bf16_kernel(X, W, Out, stride_x: tl.constexpr, stride_o: tl.constexpr,
                          D: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, triton.next_power_of_2(D))
    x = tl.load(X + row * stride_x + col, col < D, 0.).to(tl.float32)
    tl.store(Out + row * stride_o + col, _weighted_rms(x, W, col, D, EPS), col < D)


@triton.jit
def _rms_norm_quant_bf16_kernel(X, W, Codes, Scales, AG, stride_x: tl.constexpr, D: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, triton.next_power_of_2(D))
    x = tl.load(X + row * stride_x + col, col < D, 0.).to(tl.float32)
    _quant_row_bf16(_weighted_rms(x, W, col, D, 1e-5), Codes, Scales, AG, row, D)


@triton.jit
def _add_post_norm(X, Y, W_post, D: tl.constexpr):
    col = tl.arange(0, triton.next_power_of_2(D))
    off = tl.program_id(0) * D + col
    y = tl.load(Y + off, col < D, 0.).to(tl.float32)
    x = tl.load(X + off, col < D, 0.).to(tl.float32)
    # rms_norm_fp32 returns BF16. Round both that value and the sum before
    # computing the next norm so the taps and next projection see the same X.
    post = _weighted_rms(y, W_post, col, D, 1e-8)
    residual = (x + post.to(tl.float32)).to(tl.bfloat16)
    tl.store(X + off, residual, col < D)
    return residual


@triton.jit
def _residual_add_rms_norm_bf16_kernel(X, Y, W_post, W_pre, H_out,
                                      D: tl.constexpr, HAS_PRE: tl.constexpr):
    residual = _add_post_norm(X, Y, W_post, D)
    if HAS_PRE:
        col = tl.arange(0, triton.next_power_of_2(D))
        off = tl.program_id(0) * D + col
        h = _weighted_rms(residual.to(tl.float32), W_pre, col, D, 1e-5)
        tl.store(H_out + off, h, col < D)


@triton.jit
def _residual_add_rms_norm_quant_bf16_kernel(X, Y, W_post, W_pre, Codes, Scales, AG,
                                            D: tl.constexpr):
    residual = _add_post_norm(X, Y, W_post, D)
    col = tl.arange(0, triton.next_power_of_2(D))
    h = _weighted_rms(residual.to(tl.float32), W_pre, col, D, 1e-5)
    _quant_row_bf16(h, Codes, Scales, AG, tl.program_id(0), D)


@triton.jit
def _qkv_norm_rope_bf16_kernel(Raw, Cos, Sin, Q, K, V, q_scale, IS_GLOBAL: tl.constexpr):
    head = tl.program_id(0)
    tok = tl.program_id(1)
    n = tl.num_programs(1)
    col = tl.arange(0, 128)
    raw = tl.load(Raw + tok * 8704 + head * 128 + col)
    if head >= 34:
        tl.store(V + ((head - 34) * n + tok) * 128 + col, raw)
    else:
        x = raw.to(tl.float32)
        inv = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / 128.0) + 1e-5)
        norm = (x * inv).to(tl.bfloat16)
        if head < 32:
            norm = (norm.to(tl.float32) * q_scale).to(tl.bfloat16)
            dst = Q + (tok * 32 + head) * 128
        else:
            dst = K + ((head - 32) * n + tok) * 128
        if IS_GLOBAL:
            tl.store(dst + col, norm)
        else:
            # rotate_half_rope pairs d with d+64. Keep the two products
            # separately rounded, including when they nearly cancel.
            d = tl.arange(0, 64)
            c = tl.load(Cos + tok * 64 + d).to(tl.float32)
            s = tl.load(Sin + tok * 64 + d).to(tl.float32)
            lo, hi = tl.split(tl.trans(tl.reshape(norm.to(tl.float32), (2, 64))))
            tl.store(dst + d, (lo * c - hi * s).to(tl.bfloat16))
            tl.store(dst + 64 + d, (hi * c + lo * s).to(tl.bfloat16))


@triton.jit
def _sigmoid_gate_bf16_kernel(Raw, Y, Out, BLOCK: tl.constexpr):
    row = tl.program_id(1)
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = row * 4096 + col
    og = tl.load(Raw + row * 8704 + 4608 + col).to(tl.float32)
    y = tl.load(Y + off).to(tl.float32)
    tl.store(Out + off, (tl.sigmoid(og) * y).to(tl.bfloat16))


@triton.jit
def _sigmoid_gate_quant_bf16_kernel(Raw, Y, Codes, Scales, AG):
    row = tl.program_id(0)
    col = tl.arange(0, 4096)
    og = tl.load(Raw + row * 8704 + 4608 + col).to(tl.float32)
    y = tl.load(Y + row * 4096 + col).to(tl.float32)
    _quant_row_bf16((tl.sigmoid(og) * y).to(tl.bfloat16), Codes, Scales, AG, row, 4096)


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


def _use_triton(x):
    return x.is_cuda or triton.knobs.runtime.interpret


def stream(q, k, v, bank, start):
    """Q is [T,32,128]. Chunk K/V are [2,T,128], already rotated for SWA."""
    if start < PREFILL_SDPA_LIMIT or not _use_triton(q):
        return _sdpa_reference(q, k, v, bank, start)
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


def _quant_scratch(n, device):
    # Each projection consumes its input on the same stream before the next
    # epilogue overwrites it. Slice the flat storage first to keep rows packed.
    widths = (4096, DIM, FFN, 20480)
    codes = torch.empty(n * max(widths), device=device, dtype=torch.int8)
    scales = torch.empty(n, device=device, dtype=torch.float16)
    sums = torch.empty(n * (max(widths) // 256), device=device, dtype=torch.int32)
    return {k: (codes[:n * k].view(n, k), scales, sums[:n * (k // 256)].view(n, k // 256))
            for k in widths}


def _chunk_scratch(x):
    return _quant_scratch(x.size(1), x.device) if x.is_cuda else None


def _quant_for(scratch, proj, width):
    if scratch is not None and hasattr(proj, "forward_quantized"):
        return scratch.get(width)


def _project(proj, x):
    if isinstance(x, tuple):
        return proj.forward_quantized(*x, force_batched=True).unsqueeze(0)
    # Legacy projections have no way to suppress the different decode GEMV
    # reduction order. Keep their singleton on the batched path too.
    if x.size(1) == 1:
        return proj.forward(x.expand(-1, 2, -1))[:, :1]
    return proj.forward(x)


def _sdpa_reference(q, k, v, bank, start):
    """Fixed absolute tiles keep CPU SDPA reductions invariant to suffix cuts."""
    block = 128
    end = start + q.size(0)
    packed = len(bank) == 6
    lo = 0 if packed else max(0, start - WINDOW)
    if packed:
        k, v = gather(bank, 0, end)
    elif start:
        prev_k, prev_v = gather(bank, lo, start)
        k, v = torch.cat((prev_k, k), 1), torch.cat((prev_v, v), 1)
    outputs = []
    for base in range(start - start % block, end, block):
        stop = base + block
        first, last = max(start, base), min(end, stop)
        left = 0 if packed else max(0, base - WINDOW)
        query = F.pad(q[first-start:last-start], (0, 0, 0, 0, first-base, stop-last))
        # At a wrapped suffix the evicted rows only face padded queries.
        begin = max(lo, left)
        keys, values = (F.pad(t[:, begin-lo:last-lo], (0, 0, begin-left, stop-last)) for t in (k, v))
        delta = torch.arange(base, stop, device=q.device)[:, None] - torch.arange(left, stop, device=q.device)
        mask = delta >= 0
        if not packed:
            mask &= delta < WINDOW
        y = F.scaled_dot_product_attention(query.transpose(0, 1)[None], keys[None], values[None],
                                           attn_mask=mask, enable_gqa=True)
        outputs.append(y[0].transpose(0, 1)[first-base:last-base])
    return torch.cat(outputs)


def _qkv_norm_rope(raw, cos, sin, q_scale, is_global):
    n = raw.size(1)
    if _use_triton(raw):
        q = raw.new_empty((n, 32, 128))
        k = raw.new_empty((2, n, 128))
        v = torch.empty_like(k)
        _qkv_norm_rope_bf16_kernel[(36, n)](
            raw, cos, sin, q, k, v, q_scale, is_global, num_warps=1, enable_fp_fusion=False)
        return q, k, v
    q, k, v, _ = raw.split((4096, 256, 256, 4096), -1)
    q = (rms_norm_fp32(q.view(n, 32, 128), None, 1e-5).float() * q_scale).bfloat16()
    k = rms_norm_fp32(k.view(n, 2, 128), None, 1e-5).transpose(0, 1)
    if not is_global:
        q = rotate_half_rope(q, cos[0].transpose(0, 1), sin[0].transpose(0, 1))
        k = rotate_half_rope(k, cos[0], sin[0])
    return q, k.contiguous(), v.view(n, 2, 128).transpose(0, 1).contiguous()


def _sigmoid_gate(raw, y, quant=None):
    n = raw.size(1)
    if quant is not None:
        _sigmoid_gate_quant_bf16_kernel[(n,)](raw, y, *quant, num_warps=GATE_WARPS)
        return quant
    if not _use_triton(raw):
        return (torch.sigmoid(raw[..., 4608:].float()) * y.view(1, n, 4096).float()).bfloat16()
    out = raw.new_empty((1, n, 4096))
    _sigmoid_gate_bf16_kernel[(4096 // ACT_BLOCK, n)](raw, y, out, ACT_BLOCK, num_warps=ACT_WARPS)
    return out


def _attend(layer, bank, h, start, cos, sin, scratch=None):
    raw = _project(layer.qkvg_proj, h)
    q, k, v = _qkv_norm_rope(raw, cos, sin, layer.q_scale, layer.is_global)
    if layer.is_global:
        cuda.prefill_write_q4_kv_b1(bank, start, k, v)
    y = stream(q, k, v, bank, start)
    if not layer.is_global:
        # The old ring is still needed by the earliest queries of this chunk.
        cuda.prefill_write_q4_kv_b1(bank, start, k, v)
    quant = _quant_for(scratch, layer.o_proj, 4096)
    return _project(layer.o_proj, _sigmoid_gate(raw, y, quant))


def _swiglu(gu, quant=None):
    if quant is not None:
        _swiglu_quant_bf16_kernel[(gu.size(1),)](
            gu, *quant, gu.size(2) // 2, SWIGLU_BLOCK, num_warps=SWIGLU_WARPS)
        return quant
    if not _use_triton(gu):
        gate, up = gu.chunk(2, dim=-1)
        gate = gate.float()
        return ((gate * torch.sigmoid(gate)) * up.float()).bfloat16()
    n, width = gu.size(1), gu.size(2) // 2
    act = gu.new_empty((1, n, width))
    _swiglu_bf16_kernel[(width // ACT_BLOCK, n)](gu, act, width, ACT_BLOCK, num_warps=ACT_WARPS)
    return act


def _input_norm(x, weight, quant=None):
    if quant is not None:
        _rms_norm_quant_bf16_kernel[(x.size(1),)](
            x, weight, *quant, x.stride(1), DIM, num_warps=NORM_WARPS)
        return quant
    if not _use_triton(x):
        return rms_norm_fp32(x, weight, 1e-5)
    h = torch.empty_like(x)
    _rms_norm_bf16_kernel[(x.size(1),)](
        x, weight, h, x.stride(1), h.stride(1), DIM, 1e-5, num_warps=NORM_WARPS)
    return h


def _residual_norm(x, y, post, pre, h, quant=None):
    if quant is not None:
        _residual_add_rms_norm_quant_bf16_kernel[(x.size(1),)](
            x, y, post, pre, *quant, DIM, num_warps=NORM_WARPS)
        return x, quant
    if not _use_triton(x):
        x = x + rms_norm_fp32(y, post, 1e-8)
        return x, rms_norm_fp32(x, pre, 1e-5) if pre is not None else None
    # A mixed layer can switch back to a BF16 projection. The final residual
    # has no consumer for H_out, so it needs no new buffer.
    if isinstance(h, tuple):
        h = torch.empty_like(x) if pre is not None else x
    _residual_add_rms_norm_bf16_kernel[(x.size(1),)](
        x, y, post, pre if pre is not None else post, h, DIM, pre is not None, num_warps=NORM_WARPS)
    return x, h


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
    scratch = _chunk_scratch(x)
    first = engine.layers[0]
    h = _input_norm(x, first.input_layernorm, _quant_for(scratch, first.qkvg_proj, DIM))
    for i, (layer, bank) in enumerate(zip(engine.layers, banks, strict=True)):
        y = _attend(layer, bank, h, start, cos, sin, scratch)
        x, h = _residual_norm(x, y, layer.post_attention_layernorm, layer.pre_feedforward_layernorm,
                              h, _quant_for(scratch, layer.gate_up_proj, DIM))
        del y
        gu = _project(layer.gate_up_proj, h)
        act = _swiglu(gu, _quant_for(scratch, layer.down_proj, gu.size(2) // 2))
        del gu
        y = _project(layer.down_proj, act)
        del act
        nxt = engine.layers[i + 1] if i + 1 < len(engine.layers) else None
        pre = nxt.input_layernorm if nxt is not None else None
        quant = _quant_for(scratch, nxt.qkvg_proj, DIM) if nxt is not None else None
        x, h = _residual_norm(x, y, layer.post_feedforward_layernorm, pre, h, quant)
        del y
        if i in taps:
            taps[i].copy_(x[0, -1 if tap_slice is None else tap_slice])
    return x[:, -1:].contiguous()
