"""Bounded prefill using the checkpoint's batched W4A8 projections.

For the short reference range PyTorch SDPA sees the original shapes. Later
chunks use one Triton program per (query tile, head), so neither a score
matrix nor the dequantized prefix is materialized. All storage is on-device.
"""
import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from muse_w4a8_engine import rms_norm_fp32, rotate_half_rope
from . import muse_262k_cuda as cuda
from .layout import STAGE

WINDOW = 2048
SDPA_LIMIT = 3072
BLOCK_M, BLOCK_N, WARPS = 32, 32, 8


@triton.jit
def _unpack(codes, meta, row, dim, valid):
    word = tl.load(codes + row[:, None] * 64 + dim[None, :] // 2,
                   mask=valid[:, None], other=0).to(tl.int32)
    group = row[:, None] * 8 + dim[None, :] // 32
    scale = tl.load(meta + group, mask=valid[:, None], other=0.).to(tl.float32)
    off = tl.load(meta + group + 4, mask=valid[:, None], other=0.).to(tl.float32)
    x = ((word >> ((dim[None, :] & 1) * 4)) & 15).to(tl.float32)
    return ((x + off) * scale).to(tl.bfloat16)


@triton.jit
def _accumulate(q, k, v, top, mass, accum, distance, valid, GLOBAL: tl.constexpr):
    live = (distance >= 0) & valid[None, :]
    if not GLOBAL:
        live = live & (distance < 2048)
    scores = tl.dot(q, tl.trans(k), out_dtype=tl.float32) * 0.08838834764831845
    scores = tl.where(live, scores, -float("inf"))
    new_top = tl.maximum(top, tl.max(scores, 1))
    alpha = tl.exp(top - new_top)
    prob = tl.exp(scores - new_top[:, None])
    mass = mass * alpha + tl.sum(prob, 1)
    accum = tl.dot(prob, v.to(tl.float32), accum * alpha[:, None],
                   input_precision="ieee", out_dtype=tl.float32)
    return new_top, mass, accum


@triton.jit(do_not_specialize=["start", "size", "pitch", "window"],
            do_not_specialize_on_alignment=["start", "size", "pitch", "window"])
def _prefill_attention(Q, K, V, KC, KM, VC, VM, Y, start, size, pitch,
                       window, GLOBAL: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    head = tl.program_id(1)
    kv = head // 16
    begin = tl.program_id(0) * BM
    qrow = begin + tl.arange(0, BM)
    dim = tl.arange(0, 128)
    qidx = (qrow[:, None] * 32 + head) * 128 + dim[None, :]
    q = tl.load(Q + qidx, mask=qrow[:, None] < size, other=0.)
    limit = start + tl.minimum(size, begin + BM)
    top = tl.full([BM], -float("inf"), tl.float32)
    mass = tl.zeros([BM], tl.float32)
    accum = tl.zeros([BM, 128], tl.float32)
    if GLOBAL:
        # Separate loops avoid keeping both address calculations and
        # both data formats live. Only a clamped final tile may be short.
        lower = tl.minimum(window, limit)
        for base in tl.range(0, lower, BN, num_stages=1):
            t = base + tl.arange(0, BN)
            valid = t < lower
            ix = (kv * (window + 32) + t)[:, None] * 128 + dim[None, :]
            k = tl.load(K + ix, valid[:, None], 0.)
            v = tl.load(V + ix, valid[:, None], 0.)
            top, mass, accum = _accumulate(q, k, v, top, mass, accum,
                                            start + qrow[:, None] - t[None, :], valid, GLOBAL)
    else:
        lower = tl.maximum(0, start + begin + 1 - 2048)
    for base in tl.range(lower, limit, BN, num_stages=1):
        t = base + tl.arange(0, BN)
        valid = t < limit
        if GLOBAL:
            row = kv * pitch + (t - window)
            k = _unpack(KC, KM, row, dim, valid)
            v = _unpack(VC, VM, row, dim, valid)
        else:
            ring = (kv * pitch + (t & 2047))[:, None] * 128 + dim[None, :]
            chunk = (kv * size + t - start)[:, None] * 128 + dim[None, :]
            prev = (t < start) & valid
            cur = (t >= start) & valid
            k = tl.where(prev[:, None], tl.load(KC + ring, prev[:, None], 0.),
                         tl.load(K + chunk, cur[:, None], 0.))
            v = tl.where(prev[:, None], tl.load(VC + ring, prev[:, None], 0.),
                         tl.load(V + chunk, cur[:, None], 0.))
        top, mass, accum = _accumulate(q, k, v, top, mass, accum,
                                        start + qrow[:, None] - t[None, :], valid, GLOBAL)
    # Store to the caller's output dtype (BF16 in production).
    tl.store(Y + qidx, accum / mass[:, None], mask=qrow[:, None] < size)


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
    _prefill_attention[(triton.cdiv(n, BLOCK_M), 32)](
        q.contiguous(), k, v, kc, km, vc, vm, y, start, n, kc.size(1),
        window, packed, BLOCK_M, BLOCK_N, num_warps=WARPS, num_stages=1)
    return y


def gather(bank, start, end, pos=None, mask=None, depths=None, row=0):
    k = torch.empty((2, end - start, 128), dtype=torch.bfloat16, device=bank[0].device)
    v = torch.empty_like(k)
    cuda.gather_262k_b1(bank, start, end if pos is None else pos, k, v, mask, depths, row)
    return k, v


def _attend(layer, bank, h, start, cos, sin, masks):
    n = h.shape[1]
    raw = layer.qkvg_proj.forward(h)
    q, k, v, og = raw.split((4096, 256, 256, 4096), -1)
    q = (rms_norm_fp32(q.view(1, n, 32, 128), None, 1e-5).float() * layer.q_scale).bfloat16()
    k = rms_norm_fp32(k.view(1, n, 2, 128), None, 1e-5).transpose(1, 2)
    v = v.view(n, 2, 128).transpose(0, 1).contiguous()
    if layer.is_global:
        k = k[0].contiguous()
        cuda.prefill_write_q4_kv_b1(bank, start, k, v)
    else:
        q = rotate_half_rope(q.transpose(1, 2), cos, sin).transpose(1, 2)
        k = rotate_half_rope(k, cos, sin)[0].contiguous()

    if masks is None:
        y = stream(q[0], k, v, bank, start)
    else:
        if layer.is_global:
            keys, values = gather(bank, 0, start + n)
        elif start:
            old_k, old_v = gather(bank, 0, start)
            keys, values = torch.cat((old_k, k), 1), torch.cat((old_v, v), 1)
        else:
            keys, values = k, v
        y = F.scaled_dot_product_attention(
            q.transpose(1, 2), keys[None], values[None], attn_mask=masks[int(layer.is_global)],
            is_causal=start == 0 and n > 1, enable_gqa=True, scale=layer.attn_scale)
        y = y.transpose(1, 2).contiguous()[0]
    if not layer.is_global:
        # The old ring is still needed by the earliest queries of this chunk.
        cuda.prefill_write_q4_kv_b1(bank, start, k, v)
    gated = (torch.sigmoid(og.float()) * y.reshape(1, n, 4096).float()).bfloat16()
    return layer.o_proj.forward(gated)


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
    masks = None
    if start + n <= SDPA_LIMIT:
        masks = (None, None)
        if start:
            delta = pos[:, None] - torch.arange(start + n, device=x.device)[None, :]
            causal = (delta >= 0)[None, None]
            masks = (causal & (delta < WINDOW)[None, None], causal)
    for i, (layer, bank) in enumerate(zip(engine.layers, banks, strict=True)):
        h = rms_norm_fp32(x, layer.input_layernorm, 1e-5)
        y = _attend(layer, bank, h, start, cos, sin, masks)
        x = x + rms_norm_fp32(y, layer.post_attention_layernorm, 1e-8)
        del h, y
        h = rms_norm_fp32(x, layer.pre_feedforward_layernorm, 1e-5)
        gate, up = layer.gate_up_proj.forward(h).chunk(2, dim=-1)
        gate = gate.float()
        act = ((gate * torch.sigmoid(gate)) * up.float()).bfloat16()
        del h, gate, up
        y = layer.down_proj.forward(act)
        del act
        x = x + rms_norm_fp32(y, layer.post_feedforward_layernorm, 1e-8)
        del y
        if i in taps:
            taps[i].copy_(x[0, -1 if tap_slice is None else tap_slice])
    return x[:, -1:].contiguous()
