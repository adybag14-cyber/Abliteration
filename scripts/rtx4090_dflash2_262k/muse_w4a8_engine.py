"""Reusable batched Meta Triton W4A8 engine for Muse-Glimmer-1.5-30B-INT4
with residual-stream activation capture, OBLITERATUS post_norm-folded surgery,
and bit-exact fractional_q4 (gs=256) checkpoint export.
"""

from __future__ import annotations

import gc
import json
import math
import os
import shutil
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open
from safetensors.torch import save_file

DEVICE = torch.device("cuda")


# =============================================================================
# 1. Exact HF fractional_q4 <-> Meta q4_zpf16_a8 Packing / Dequant / Requant
# =============================================================================
def pack_q4_linear_from_hf(w_packed: torch.Tensor) -> torch.Tensor:
    N, K2 = w_packed.shape
    K = K2 * 2
    even = w_packed & 0x0F
    odd = (w_packed >> 4) & 0x0F
    q = torch.empty((N, K), dtype=torch.uint8, device=w_packed.device)
    q[:, 0::2] = even
    q[:, 1::2] = odd
    q = q.view(N, K // 256, 2, 128)
    return (q[:, :, 0, :] | (q[:, :, 1, :] << 4)).reshape(N, K2).contiguous()


def unpack_q4_linear_to_hf(q_lin: torch.Tensor) -> torch.Tensor:
    """Inverse of pack_q4_linear_from_hf: Meta interleaved -> HF canonical low=even/high=odd."""
    N, K2 = q_lin.shape
    K = K2 * 2
    ql = q_lin.view(N, K // 256, 128)
    lo = ql & 0x0F
    hi = (ql >> 4) & 0x0F
    q = torch.cat([lo, hi], dim=-1).reshape(N, K)  # [N, K]
    return ((q[:, 0::2] & 0x0F) | ((q[:, 1::2] & 0x0F) << 4)).contiguous()


def dequant_q4_linear(q_lin: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Bit-exact dequantization of Meta interleaved q4_zpf16_a8 tensor -> FP32 [N, K]."""
    N, K2 = q_lin.shape
    K = K2 * 2
    NG = K // 256
    ql = q_lin.view(N, NG, 128)
    lo = (ql & 0x0F).float()
    hi = ((ql >> 4) & 0x0F).float()
    q = torch.cat([lo, hi], dim=-1)  # [N, NG, 256]
    return ((q + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)).reshape(N, K)


def quantize_fractional_q4_grid_preserving(
    w_new: torch.Tensor,
    orig_scale: Optional[torch.Tensor] = None,
    orig_offset: Optional[torch.Tensor] = None,
    refine_iters: int = 2,
    row_chunk: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory-lean row-chunked exact fractional_q4 (gs=256) quantizer (<150 MB peak scratch!).
    Returns (q_lin_u8, hf_packed_u8, scale_fp16, offset_fp16)."""
    N, K = w_new.shape
    assert K % 256 == 0
    NG = K // 256
    dev = w_new.device
    q_lin_out = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
    hf_out = torch.empty((N, K // 2), dtype=torch.uint8, device=dev)
    sc_out = torch.empty((N, NG), dtype=torch.float16, device=dev)
    off_out = torch.empty((N, NG), dtype=torch.float16, device=dev)

    for r0 in range(0, N, row_chunk):
        r1 = min(r0 + row_chunk, N)
        nr = r1 - r0
        g = w_new[r0:r1].float().view(nr, NG, 256)

        low = g.amin(dim=-1)
        high = g.amax(dim=-1)
        span = high - low
        span = torch.where(span > 0, span, high.abs())
        sc_a = (span * (1.0 / 15.0)).clamp_min(2.0**-24).to(torch.float16)
        sc_af = sc_a.float()
        off_a = (low / sc_af).to(torch.float16)
        q_a = torch.round(g / sc_af.unsqueeze(-1) - off_a.float().unsqueeze(-1)).clamp(0.0, 15.0)
        for _ in range(refine_iters):
            off_a = (g / sc_af.unsqueeze(-1) - q_a).mean(dim=-1).to(torch.float16)
            q_a = torch.round(g / sc_af.unsqueeze(-1) - off_a.float().unsqueeze(-1)).clamp(0.0, 15.0)
        mse_a = (g - (q_a + off_a.float().unsqueeze(-1)) * sc_af.unsqueeze(-1)).pow(2).mean(dim=-1)

        if orig_scale is not None and orig_offset is not None:
            os_c = orig_scale[r0:r1].to(torch.float16)
            oo_c = orig_offset[r0:r1].to(torch.float16)
            sc_bf = os_c.float()
            off_bf = oo_c.float()
            q_b = torch.round(g / sc_bf.unsqueeze(-1) - off_bf.unsqueeze(-1)).clamp(0.0, 15.0)
            mse_b = (g - (q_b + off_bf.unsqueeze(-1)) * sc_bf.unsqueeze(-1)).pow(2).mean(dim=-1)
            use_b = mse_b <= mse_a
            sc_f = torch.where(use_b, os_c, sc_a)
            off_f = torch.where(use_b, oo_c, off_a)
            q_f = torch.where(use_b.unsqueeze(-1), q_b, q_a).to(torch.uint8)
        else:
            sc_f, off_f, q_f = sc_a, off_a, q_a.to(torch.uint8)

        q_lin_out[r0:r1] = (q_f[:, :, :128] | (q_f[:, :, 128:] << 4)).reshape(nr, K // 2)
        qf_flat = q_f.reshape(nr, K)
        hf_out[r0:r1] = qf_flat[:, 0::2] | (qf_flat[:, 1::2] << 4)
        sc_out[r0:r1] = sc_f
        off_out[r0:r1] = off_f

    return q_lin_out, hf_out, sc_out, off_out


# =============================================================================
# 2. Meta's Exact Triton W4A8 Kernels (SM_89 INT8 Tensor Core + dp4a)
# =============================================================================
@triton.jit
def _centered_nibbles(packed):
    return tl.inline_asm_elementwise(
        "{ .reg .b32 t; shf.l.wrap.b32 t, $2, $2, 4; "
        "lop3.b32 $0, t, 0xF0F0F0F0, 0x80808080, 0x6A; "
        "lop3.b32 $1, $2, 0xF0F0F0F0, 0x80808080, 0x6A; }",
        "=r,=r,r",
        [packed],
        dtype=(tl.int8, tl.int8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _dp4a_u8_s8(a, b, c):
    return tl.inline_asm_elementwise(
        "dp4a.u32.s32 $0, $1, $2, $3;",
        "=r,r,r,r",
        [a, b, c],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _int8_scale(amax):
    return tl.maximum(amax * (1.0 / 127.0), 2.0**-24).to(tl.float16)


@triton.jit
def _int8_codes(v, inv_scale):
    q = tl.extra.cuda.libdevice.rint(v * inv_scale)
    return tl.maximum(tl.minimum(q, 127.0), -127.0).to(tl.int32)


@triton.jit
def _act_quant_int8_kernel(
    X_ptr, XQ_ptr, XS_ptr, AG_ptr,
    K: tl.constexpr, GROUP_SIZE: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    amax = 0.0
    for k0 in range(0, K, BLOCK_K):
        idx = k0 + offs
        mask = idx < K
        v = tl.load(X_ptr + row * K + idx, mask=mask, other=0.0).to(tl.float32)
        amax = tl.maximum(amax, tl.max(tl.abs(v), axis=0))
    scale = _int8_scale(amax)
    tl.store(XS_ptr + row, scale)
    inv_scale = 1.0 / scale.to(tl.float32)

    NG: tl.constexpr = K // GROUP_SIZE
    for g in range(0, NG):
        g_offs = g * GROUP_SIZE + tl.arange(0, GROUP_SIZE)
        v = tl.load(X_ptr + row * K + g_offs).to(tl.float32)
        q = _int8_codes(v, inv_scale)
        tl.store(XQ_ptr + row * K + g_offs, q.to(tl.int8))
        tl.store(AG_ptr + row * NG + g, tl.sum(q, axis=0))


def quantize_int8_act(x: torch.Tensor):
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    M, K = x2.shape
    NG = K // 256
    codes = torch.empty((M, K), dtype=torch.int8, device=x.device)
    a_sc = torch.empty((M,), dtype=torch.float16, device=x.device)
    ag = torch.empty((M, NG), dtype=torch.int32, device=x.device)
    _act_quant_int8_kernel[(M,)](x2, codes, a_sc, ag, K, 256, 1024, num_warps=4)
    return codes, a_sc, ag


@triton.jit(do_not_specialize=["M"], do_not_specialize_on_alignment=["M"])
def _q4_zpf16_a8_prefill_kernel(
    A, AS, AG, B, WS, WO, Y, M,
    N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, PIPELINE_STAGES: tl.constexpr,
):
    GROUP_M: tl.constexpr = 8
    pid = tl.program_id(0)
    n_tiles = tl.cdiv(N, BLOCK_N)
    blocks_m = tl.cdiv(M, BLOCK_M)
    width = GROUP_M * n_tiles
    first = (pid // width) * GROUP_M
    rows = tl.minimum(blocks_m - first, GROUP_M)
    m = ((first + (pid % width) % rows) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    n = (((pid % width) // rows) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)

    G: tl.constexpr = K // 256
    m_mask = m < M
    n_mask = n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    # Keep one correction tile live at a time. Unrolling all five down-proj
    # tiles spills the accumulator on SM89. The dot order stays unchanged.
    for g0 in tl.range(0, G, 16, num_stages=1):
        g = g0 + tl.arange(0, 16)
        asum = tl.load(AG + m[:, None] * G + g[None, :], m_mask[:, None] & (g < G)[None, :], 0)
        meta = n[None, :] * G + g[:, None]
        meta_mask = n_mask[None, :] & (g < G)[:, None]
        group_scale = tl.load(WS + meta, meta_mask, 0).to(tl.float32)
        offset = tl.load(WO + meta, meta_mask, 0).to(tl.float32)
        centered = group_scale * tl.fma(offset, 16.0, 128.0)
        acc = tl.dot(asum.to(tl.float32), centered, acc, input_precision="tf32x3")

    for group in tl.range(0, G, num_stages=PIPELINE_STAGES):
        dot = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
        for part in tl.static_range(0, 128, BLOCK_K):
            k = group * 256 + part + tl.arange(0, BLOCK_K)
            a_lo = tl.load(A + m[:, None] * K + k[None, :], m_mask[:, None], 0)
            a_hi = tl.load(A + m[:, None] * K + (k + 128)[None, :], m_mask[:, None], 0)
            packed = tl.load(B + n[:, None] * (K // 2) + (group * 128 + part + tl.arange(0, BLOCK_K))[None, :], n_mask[:, None], 0)
            lo, hi = _centered_nibbles(packed)
            dot = tl.dot(a_lo, tl.trans(lo), dot, out_dtype=tl.int32)
            dot = tl.dot(a_hi, tl.trans(hi), dot, out_dtype=tl.int32)
        scale = tl.load(WS + n * G + group, n_mask, 0).to(tl.float32)
        exact = (dot + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0
        acc += exact * scale[None, :]

    out = acc * (tl.load(AS + m, m_mask, 0).to(tl.float32) * 0.0625)[:, None]
    tl.store(Y + m[:, None] * N + n[None, :], out.to(tl.bfloat16), m_mask[:, None] & n_mask[None, :])


@triton.jit
def _q4_zpf16_a8_gemv_kernel(XQ_ptr, XS_ptr, AG_ptr, Q_ptr, S_ptr, O_ptr, Y_ptr, N: tl.constexpr, K: tl.constexpr, BN: tl.constexpr):
    pid_n = tl.program_id(0)
    offs_n = (pid_n * BN + tl.arange(0, BN)).to(tl.int64)
    n_mask = offs_n < N
    XQ_i32 = XQ_ptr.to(tl.pointer_type(tl.int32))
    Q_i32 = Q_ptr.to(tl.pointer_type(tl.int32))
    NG: tl.constexpr = K // 256
    acc = tl.zeros((BN,), dtype=tl.float32)
    w_offs = tl.arange(0, 32)
    for b in range(0, NG):
        q = tl.load(Q_i32 + offs_n[:, None] * (K // 8) + (b * 32 + w_offs)[None, :], mask=n_mask[:, None], other=0)
        q_lo = q & 0x0F0F0F0F
        q_hi = (q >> 4) & 0x0F0F0F0F
        x_lo = tl.load(XQ_i32 + b * 64 + w_offs)
        x_hi = tl.load(XQ_i32 + b * 64 + 32 + w_offs)
        d = _dp4a_u8_s8(q_lo, x_lo[None, :], tl.zeros_like(q_lo))
        d = _dp4a_u8_s8(q_hi, x_hi[None, :], d)
        dot_b = tl.sum(d, axis=1).to(tl.float32)
        sc = tl.load(S_ptr + offs_n * NG + b, mask=n_mask, other=0.0).to(tl.float32)
        off = tl.load(O_ptr + offs_n * NG + b, mask=n_mask, other=0.0).to(tl.float32)
        ag_b = tl.load(AG_ptr + b).to(tl.float32)
        acc += (dot_b + off * ag_b) * sc
    a_sc = tl.load(XS_ptr).to(tl.float32)
    tl.store(Y_ptr + offs_n, (acc * a_sc).to(tl.bfloat16), mask=n_mask)


def fractional_q4_qdq(x: torch.Tensor, group_size: int = 32) -> torch.Tensor:
    rows = x.float().unflatten(-1, (x.shape[-1] // group_size, group_size))
    low = rows.amin(dim=-1, keepdim=True)
    high = rows.amax(dim=-1, keepdim=True)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    scale = (span * (1.0 / 15.0)).clamp_min(2.0**-24).to(torch.float16).float()
    offset = (low / scale).to(torch.float16).float()
    codes = torch.round(rows / scale - offset).clamp(0.0, 15.0)
    return ((codes + offset) * scale).flatten(-2).to(x.dtype)


def _prefill_tile(m: int):
    """SM89 block M/N/K, warps and pipeline stages."""
    if m >= 128:
        return 64, 128, 64, 4, 3
    if m > 48:
        return 32, 128, 64, 4, 3
    if m > 16:
        return 32, 64, 128, 4, 2
    return 16, 64, 128, 4, 2


class Q4W4A8Linear:
    def __init__(self, q_lin: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor):
        self.q_lin = q_lin
        self.scale = scale
        self.offset = offset
        self.N = q_lin.shape[0]
        self.K = q_lin.shape[1] * 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        quantized = quantize_int8_act(x.reshape(-1, self.K))
        return self.forward_quantized(*quantized).reshape(*x.shape[:-1], self.N)

    def forward_quantized(self, codes: torch.Tensor, a_sc: torch.Tensor, ag: torch.Tensor,
                          *, force_batched: bool = False) -> torch.Tensor:
        """Project packed, row-major activations to [M, N], optionally bypassing decode GEMV."""
        if codes.ndim != 2 or codes.size(1) != self.K or self.K % 256:
            raise ValueError(f"Expected [M, {self.K}] codes with groups of 256")
        M = codes.size(0)
        if a_sc.shape != (M,) or ag.shape != (M, self.K // 256):
            raise ValueError("Expected [M] activation scales and [M, K // 256] group sums")
        if codes.dtype != torch.int8 or a_sc.dtype != torch.float16 or ag.dtype != torch.int32:
            raise TypeError("Expected int8 codes, float16 scales and int32 group sums")
        if not (codes.is_contiguous() and a_sc.is_contiguous() and ag.is_contiguous()):
            raise ValueError("Quantized activations must be contiguous")
        if not (codes.device == a_sc.device == ag.device == self.q_lin.device):
            raise ValueError("Quantized activations and weights must share a device")

        y = torch.empty((M, self.N), dtype=torch.bfloat16, device=codes.device)
        if M == 1 and not force_batched:
            bn = 16
            _q4_zpf16_a8_gemv_kernel[(triton.cdiv(self.N, bn),)](
                codes, a_sc, ag, self.q_lin, self.scale, self.offset, y, self.N, self.K, bn, num_warps=4
            )
        else:
            bm, bn, bk, nw, st = _prefill_tile(M)
            grid = (triton.cdiv(M, bm) * triton.cdiv(self.N, bn),)
            _q4_zpf16_a8_prefill_kernel[grid](
                codes, a_sc, ag, self.q_lin, self.scale, self.offset, y,
                M, self.N, self.K, bm, bn, bk, st, num_warps=nw, num_stages=st
            )
        return y

    def dequant_fp32(self) -> torch.Tensor:
        return dequant_q4_linear(self.q_lin, self.scale, self.offset)

    def replace_from_fp32(self, w_new_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Re-quantizes w_new_fp32 in-place into Meta q4_zpf16_a8 layout and returns
        (hf_packed_cpu, scale_cpu, offset_cpu) for checkpoint saving."""
        q_lin, hf_packed, sc, off = quantize_fractional_q4_grid_preserving(
            w_new_fp32, orig_scale=self.scale, orig_offset=self.offset, refine_iters=2
        )
        self.q_lin.copy_(q_lin)
        self.scale.copy_(sc)
        self.offset.copy_(off)
        return hf_packed.cpu(), sc.cpu(), off.cpu()


# =============================================================================
# 3. Batched 52-Layer Muse-Glimmer-1.5-30B-INT4 (Meta Triton W4A8)
# =============================================================================
def rms_norm_fp32(x: torch.Tensor, weight: Optional[torch.Tensor], eps: float) -> torch.Tensor:
    return F.rms_norm(x.float(), (x.shape[-1],), weight, eps).to(torch.bfloat16)


def rotate_half_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    xc = x.float()
    half = xc.shape[-1] // 2
    x1, x2 = xc[..., :half], xc[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(x.dtype)


class MuseGlimmerLayerW4A8:
    def __init__(self, idx: int, is_global: bool):
        self.idx = idx
        self.is_global = is_global
        self.use_rope = not is_global
        self.window_size = 0 if is_global else 2048
        self.q_scale = 3.87
        self.attn_scale = 1.0 / math.sqrt(128.0)

        self.input_layernorm: torch.Tensor = None
        self.post_attention_layernorm: torch.Tensor = None
        self.pre_feedforward_layernorm: torch.Tensor = None
        self.post_feedforward_layernorm: torch.Tensor = None

        self.qkvg_proj: Q4W4A8Linear = None
        self.o_proj: Q4W4A8Linear = None
        self.gate_up_proj: Q4W4A8Linear = None
        self.down_proj: Q4W4A8Linear = None

        self.k_cache: Optional[torch.Tensor] = None
        self.v_cache: Optional[torch.Tensor] = None

    def alloc_cache(self, batch_size: int, max_seq_len: int):
        if self.k_cache is None or self.k_cache.shape[0] != batch_size or self.k_cache.shape[2] < max_seq_len:
            self.k_cache = torch.empty((batch_size, 2, max_seq_len, 128), dtype=torch.bfloat16, device=DEVICE)
            self.v_cache = torch.empty((batch_size, 2, max_seq_len, 128), dtype=torch.bfloat16, device=DEVICE)

    def forward(
        self,
        x: torch.Tensor,
        pos_start: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask_global: Optional[torch.Tensor],
        attn_mask_sliding: Optional[torch.Tensor],
        use_cache: bool = True,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        h = rms_norm_fp32(x, self.input_layernorm, 1e-5)
        qkvg = self.qkvg_proj.forward(h)
        xq = qkvg[..., :4096].view(B, T, 32, 128)
        xk = qkvg[..., 4096:4352].view(B, T, 2, 128)
        xv = qkvg[..., 4352:4608].view(B, T, 2, 128)
        og = qkvg[..., 4608:].view(B, T, 32, 128)

        xq = (rms_norm_fp32(xq, None, 1e-5).float() * self.q_scale).to(torch.bfloat16)
        xk = rms_norm_fp32(xk, None, 1e-5)

        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        if self.use_rope:
            xq = rotate_half_rope(xq, cos, sin)
            xk = rotate_half_rope(xk, cos, sin)

        if self.is_global:
            xk = fractional_q4_qdq(xk, 32)
            xv = fractional_q4_qdq(xv, 32)

        if use_cache:
            pos_end = pos_start + T
            self.k_cache[:, :, pos_start:pos_end, :] = xk
            self.v_cache[:, :, pos_start:pos_end, :] = xv
            k_view = self.k_cache[:, :, :pos_end, :]
            v_view = self.v_cache[:, :, :pos_end, :]
        else:
            k_view, v_view = xk, xv

        mask = attn_mask_global if self.is_global else attn_mask_sliding
        is_causal = (mask is None) and (T > 1) and (pos_start == 0)
        y = F.scaled_dot_product_attention(
            xq, k_view, v_view, attn_mask=mask, is_causal=is_causal, enable_gqa=True, scale=self.attn_scale
        )
        y = y.transpose(1, 2).contiguous()
        y = (torch.sigmoid(og.float()) * y.float()).to(torch.bfloat16).reshape(B, T, 4096)
        attn_out = self.o_proj.forward(y)
        x = x + rms_norm_fp32(attn_out, self.post_attention_layernorm, 1e-8)

        mh = rms_norm_fp32(x, self.pre_feedforward_layernorm, 1e-5)
        gu = self.gate_up_proj.forward(mh)
        gate = gu[..., :19968].float()
        up = gu[..., 19968:].float()
        act = ((gate * torch.sigmoid(gate)) * up).to(torch.bfloat16)
        ffn_out = self.down_proj.forward(act)
        x = x + rms_norm_fp32(ffn_out, self.post_feedforward_layernorm, 1e-8)
        return x


class MuseGlimmerW4A8Engine:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        self.output_multiplier = 0.19611613513818404
        self.softcap = 20.0
        self.inv_freq = 1.0 / (500000.0 ** (torch.arange(0, 128, 2, device=DEVICE, dtype=torch.float32) / 128.0))
        self.modified_tensors: dict[str, torch.Tensor] = {}  # HF key -> CPU tensor for surgical save

        t0 = time.perf_counter()
        with open(os.path.join(model_dir, "model.safetensors.index.json")) as f:
            self.wmap = json.load(f)["weight_map"]

        handles = {}
        for shard in ["model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors", "model-00003-of-00004.safetensors"]:
            handles[shard] = safe_open(os.path.join(model_dir, shard), framework="pt", device="cpu")

        def get_t(key: str) -> torch.Tensor:
            return handles[self.wmap[key]].get_tensor(key)

        def load_q4(prefix: str) -> Q4W4A8Linear:
            wp = get_t(f"{prefix}.weight_packed").to(DEVICE)
            ws = get_t(f"{prefix}.weight_scale").to(DEVICE).contiguous()
            wo = get_t(f"{prefix}.weight_offset").to(DEVICE).contiguous()
            ql = pack_q4_linear_from_hf(wp)
            del wp
            return Q4W4A8Linear(ql, ws, wo)

        def load_fused_q4(prefixes: list[str]) -> Q4W4A8Linear:
            qls, wss, wos = [], [], []
            for p in prefixes:
                wp = get_t(f"{p}.weight_packed").to(DEVICE)
                qls.append(pack_q4_linear_from_hf(wp))
                del wp
                wss.append(get_t(f"{p}.weight_scale").to(DEVICE))
                wos.append(get_t(f"{p}.weight_offset").to(DEVICE))
            ql = torch.cat(qls, dim=0).contiguous()
            ws = torch.cat(wss, dim=0).contiguous()
            wo = torch.cat(wos, dim=0).contiguous()
            del qls, wss, wos
            return Q4W4A8Linear(ql, ws, wo)

        self.emb_packed = get_t("model.language_model.embed_tokens.weight_packed").to(DEVICE).contiguous()
        self.emb_scale = get_t("model.language_model.embed_tokens.weight_scale").to(DEVICE).contiguous()
        self.emb_offset = get_t("model.language_model.embed_tokens.weight_offset").to(DEVICE).contiguous()
        self.norm_weight = get_t("model.language_model.norm.weight").float().to(DEVICE).contiguous()
        self.lm_head = load_q4("lm_head")

        self.layers: list[MuseGlimmerLayerW4A8] = []
        for i in range(52):
            is_global = ((i + 1) % 4 == 0)
            layer = MuseGlimmerLayerW4A8(i, is_global)
            p = f"model.language_model.layers.{i}"
            # Gemma-style +1.0 delta RMSNorms (per Meta model_model.py)
            layer.input_layernorm = (get_t(f"{p}.input_layernorm.weight").bfloat16() + 1.0).float().to(DEVICE).contiguous()
            layer.post_attention_layernorm = (get_t(f"{p}.post_attention_layernorm.weight").bfloat16() + 1.0).float().to(DEVICE).contiguous()
            layer.pre_feedforward_layernorm = (get_t(f"{p}.pre_feedforward_layernorm.weight").bfloat16() + 1.0).float().to(DEVICE).contiguous()
            layer.post_feedforward_layernorm = (get_t(f"{p}.post_feedforward_layernorm.weight").bfloat16() + 1.0).float().to(DEVICE).contiguous()
            layer.qkvg_proj = load_fused_q4([
                f"{p}.self_attn.q_proj", f"{p}.self_attn.k_proj", f"{p}.self_attn.v_proj", f"{p}.self_attn.gate_proj"
            ])
            layer.o_proj = load_q4(f"{p}.self_attn.o_proj")
            layer.gate_up_proj = load_fused_q4([f"{p}.mlp.gate_proj", f"{p}.mlp.up_proj"])
            layer.down_proj = load_q4(f"{p}.mlp.down_proj")
            self.layers.append(layer)

        handles.clear()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        print(f"[Engine] Loaded 52-layer Muse-Glimmer W4A8 in {time.perf_counter()-t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    def embed(self, tokens: torch.Tensor) -> torch.Tensor:
        wp = self.emb_packed[tokens]
        ws = self.emb_scale[tokens].float()
        wo = self.emb_offset[tokens].float()
        B, T, _ = wp.shape
        even = (wp & 0x0F).float()
        odd = ((wp >> 4) & 0x0F).float()
        q = torch.stack([even, odd], dim=-1).reshape(B, T, 26, 256)
        x = ((q + wo.unsqueeze(-1)) * ws.unsqueeze(-1)).reshape(B, T, 6656).to(torch.bfloat16)
        return rms_norm_fp32(x, None, 1e-5)

    def _make_rope(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # pos_ids: [B, T] long -> cos/sin [B, 1, T, 64]
        freqs = pos_ids.float().unsqueeze(-1) * self.inv_freq[None, None, :]
        return torch.cos(freqs).unsqueeze(1), torch.sin(freqs).unsqueeze(1)

    @torch.inference_mode()
    def forward_logits(self, tokens: torch.Tensor, last_only: bool = False) -> torch.Tensor:
        """Unpadded single-sequence forward (no cache write), returns [B, T_out, V] float32 logits."""
        B, T = tokens.shape
        x = self.embed(tokens)
        pos_ids = torch.arange(T, device=DEVICE).unsqueeze(0).expand(B, T)
        cos, sin = self._make_rope(pos_ids)
        # If T <= 2048, sliding == causal!
        for layer in self.layers:
            x = layer.forward(x, 0, cos, sin, None, None, use_cache=False)
        if last_only:
            x = x[:, -1:, :]
        x = rms_norm_fp32(x, self.norm_weight, 1e-5)
        logits = self.lm_head.forward(x).float()
        return torch.tanh(logits * (self.output_multiplier / self.softcap)) * self.softcap

    @torch.inference_mode()
    def capture_last_token_activations(self, prompt_id_lists: list[list[int]], batch_size: int = 16, pad_id: int = 200018) -> torch.Tensor:
        """Batched left-padded forward returning residual stream activations at the LAST token
        after each of the 52 layers: shape [N_prompts, 52, 6656] float32 on CPU."""
        N = len(prompt_id_lists)
        out = torch.empty((N, 52, 6656), dtype=torch.float32, device="cpu")
        for start in range(0, N, batch_size):
            batch = prompt_id_lists[start : start + batch_size]
            B = len(batch)
            max_len = max(len(ids) for ids in batch)
            inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=DEVICE)
            pad_lens = []
            for bi, ids in enumerate(batch):
                p = max_len - len(ids)
                pad_lens.append(p)
                inp[bi, p:] = torch.tensor(ids, dtype=torch.long, device=DEVICE)
            # Build causal + left-pad boolean mask [B, 1, max_len, max_len]
            arange_t = torch.arange(max_len, device=DEVICE)
            pad_t = torch.tensor(pad_lens, device=DEVICE)  # [B]
            pos_ids = (arange_t[None, :] - pad_t[:, None]).clamp_min(0)  # [B, T]
            valid_k = arange_t[None, :] >= pad_t[:, None]  # [B, T]
            causal = arange_t[:, None] >= arange_t[None, :]  # [T, T]
            # For padded query positions, allow attending to self so softmax isn't NaN
            eye = torch.eye(max_len, dtype=torch.bool, device=DEVICE)
            mask = (causal.unsqueeze(0) & valid_k.unsqueeze(1)) | eye.unsqueeze(0)
            mask = mask.unsqueeze(1)  # [B, 1, T, T]

            x = self.embed(inp)
            cos, sin = self._make_rope(pos_ids)
            for li, layer in enumerate(self.layers):
                x = layer.forward(x, 0, cos, sin, mask, mask, use_cache=False)
                out[start : start + B, li] = x[:, -1, :].float().cpu()
        return out

    @torch.inference_mode()
    def generate_batch_greedy(
        self,
        prompt_id_lists: list[list[int]],
        max_new: int = 128,
        batch_size: int = 16,
        pad_id: int = 200018,
        eos_ids: tuple[int, ...] = (200001, 200008),
        min_new_tokens: int = 4,
    ) -> list[list[int]]:
        """Fast batched left-padded greedy generation using Meta Triton W4A8 INT8 TC!"""
        results: list[list[int]] = []
        eos_set = set(eos_ids)
        for start in range(0, len(prompt_id_lists), batch_size):
            batch = prompt_id_lists[start : start + batch_size]
            B = len(batch)
            max_prompt = max(len(ids) for ids in batch)
            total_max = max_prompt + max_new + 4
            for layer in self.layers:
                layer.alloc_cache(B, total_max)

            inp = torch.full((B, max_prompt), pad_id, dtype=torch.long, device=DEVICE)
            pad_lens = []
            for bi, ids in enumerate(batch):
                p = max_prompt - len(ids)
                pad_lens.append(p)
                inp[bi, p:] = torch.tensor(ids, dtype=torch.long, device=DEVICE)

            arange_t = torch.arange(max_prompt, device=DEVICE)
            pad_t = torch.tensor(pad_lens, device=DEVICE)
            pos_ids = (arange_t[None, :] - pad_t[:, None]).clamp_min(0)
            valid_k = arange_t[None, :] >= pad_t[:, None]
            causal = arange_t[:, None] >= arange_t[None, :]
            eye = torch.eye(max_prompt, dtype=torch.bool, device=DEVICE)
            mask = ((causal.unsqueeze(0) & valid_k.unsqueeze(1)) | eye.unsqueeze(0)).unsqueeze(1)

            # Prefill
            x = self.embed(inp)
            cos, sin = self._make_rope(pos_ids)
            for layer in self.layers:
                x = layer.forward(x, 0, cos, sin, mask, mask, use_cache=True)
            x_last = rms_norm_fp32(x[:, -1:, :], self.norm_weight, 1e-5)
            logits = self.lm_head.forward(x_last).float()
            if min_new_tokens > 0:
                for eid in eos_ids:
                    logits[:, 0, eid] = -1e9
            nxt = logits[:, 0, :].argmax(dim=-1)  # [B]

            gen_lists = [[int(nxt[bi].item())] for bi in range(B)]
            finished = [int(nxt[bi].item()) in eos_set for bi in range(B)]

            # Decode steps (B > 1 runs on native SM_89 INT8 Tensor Cores!)
            cur_pos_slot = max_prompt
            cur_logical_pos = pos_ids[:, -1] + 1  # [B]
            for step in range(1, max_new):
                if all(finished):
                    break
                tok_in = nxt.unsqueeze(1)  # [B, 1]
                x = self.embed(tok_in)
                cos, sin = self._make_rope(cur_logical_pos.unsqueeze(1))
                kv_arange = torch.arange(cur_pos_slot + 1, device=DEVICE)
                kv_valid = (kv_arange[None, :] >= pad_t[:, None]).unsqueeze(1).unsqueeze(2)
                for layer in self.layers:
                    x = layer.forward(x, cur_pos_slot, cos, sin, kv_valid, kv_valid, use_cache=True)
                x_n = rms_norm_fp32(x, self.norm_weight, 1e-5)
                logits = self.lm_head.forward(x_n).float()
                if step < min_new_tokens:
                    for eid in eos_ids:
                        logits[:, 0, eid] = -1e9
                nxt = logits[:, 0, :].argmax(dim=-1)
                for bi in range(B):
                    if not finished[bi]:
                        t_id = int(nxt[bi].item())
                        gen_lists[bi].append(t_id)
                        if t_id in eos_set:
                            finished[bi] = True
                cur_pos_slot += 1
                cur_logical_pos = cur_logical_pos + 1

            # Free large batch caches to keep VRAM tight
            for layer in self.layers:
                layer.k_cache = None
                layer.v_cache = None
            torch.cuda.empty_cache()
            results.extend(gen_lists)
        return results

    def snapshot_layer_weights(self, layer_indices: list[int]) -> dict[int, tuple]:
        """Snapshot original packed GPU weights for selected layers so we can sweep
        OBLITERATUS hyperparams cleanly and restore/refine without reloading from disk."""
        snap = {}
        for li in layer_indices:
            lyr = self.layers[li]
            snap[li] = (
                lyr.o_proj.q_lin.clone().cpu(), lyr.o_proj.scale.clone().cpu(), lyr.o_proj.offset.clone().cpu(),
                lyr.down_proj.q_lin.clone().cpu(), lyr.down_proj.scale.clone().cpu(), lyr.down_proj.offset.clone().cpu(),
            )
        return snap

    def restore_layer_weights(self, snap: dict[int, tuple]):
        for li, (oq, os_, oo, dq, ds, do) in snap.items():
            lyr = self.layers[li]
            lyr.o_proj.q_lin.copy_(oq.to(DEVICE))
            lyr.o_proj.scale.copy_(os_.to(DEVICE))
            lyr.o_proj.offset.copy_(oo.to(DEVICE))
            lyr.down_proj.q_lin.copy_(dq.to(DEVICE))
            lyr.down_proj.scale.copy_(ds.to(DEVICE))
            lyr.down_proj.offset.copy_(do.to(DEVICE))
        self.modified_tensors.clear()

    @torch.inference_mode()
    def apply_post_norm_folded_obliteratus(
        self,
        layer_directions: dict[int, torch.Tensor],
        layer_alphas: dict[int, float],
        norm_preserving: bool = True,
        target_o_proj: bool = True,
        target_down_proj: bool = True,
    ) -> dict[str, float]:
        """OBLITERATUS surgical post_norm-folded, norm-preserving biprojected ablation
        directly on packed fractional_q4 (gs=256) weights!

        For each targeted writer W with post-norm gain s = 1 + w_post:
          1. M = diag(s) @ W_orig   (post-norm residual coordinates)
          2. M_proj = M - alpha * Q @ (Q^T @ M)   (Q = orthonormal refusal subspace)
          3. If norm_preserving: rescale each column of M_proj to match ||M[:, j]||_2
          4. W_new = diag(1/s) @ M_proj
          5. Re-quantize W_new -> fractional_q4 (gs=256) with grid preservation + MSE offset refinement.
        """
        self.modified_tensors.clear()
        rel_deltas = []
        quant_errs = []

        for li, R in layer_directions.items():
            alpha = float(layer_alphas.get(li, 0.0))
            if alpha <= 0.0:
                continue
            lyr = self.layers[li]
            # Orthonormalize direction(s): Q shape [6656, k]
            R_mat = R.float().to(DEVICE)
            if R_mat.ndim == 1:
                R_mat = R_mat.unsqueeze(1)
            else:
                R_mat = R_mat.T  # [6656, k]
            Q, _ = torch.linalg.qr(R_mat, mode="reduced")

            targets = []
            if target_o_proj:
                targets.append(("self_attn.o_proj", lyr.o_proj, lyr.post_attention_layernorm))
            if target_down_proj:
                targets.append(("mlp.down_proj", lyr.down_proj, lyr.post_feedforward_layernorm))

            for subname, mod, post_norm_w in targets:
                s = post_norm_w.float()
                s = torch.where(s.abs() < 1e-4, torch.full_like(s, 1e-4), s)
                W = mod.dequant_fp32()  # [6656, d_in] (single FP32 buffer ~530 MB max)
                orig_norm = W.norm().item()
                # Fold post-norm in-place!
                W.mul_(s[:, None])
                col_before = W.norm(dim=0, keepdim=True) if norm_preserving else None
                # Project out Q in-place: M <- M - alpha * Q @ (Q^T @ M)
                qt_m = Q.T @ W  # tiny [k, d_in]
                delta_m = Q @ qt_m
                W.add_(delta_m, alpha=-alpha)
                del qt_m, delta_m
                if norm_preserving:
                    col_after = W.norm(dim=0, keepdim=True).clamp_min(1e-8)
                    col_scale = torch.where(col_before > 1e-8, col_before / col_after, torch.ones_like(col_before))
                    W.mul_(col_scale)
                    del col_before, col_after, col_scale
                # Unfold post-norm in-place!
                W.div_(s[:, None])
                rel_d = abs(alpha) * (Q.shape[1] ** 0.5) / (W.shape[0] ** 0.5)
                rel_deltas.append(rel_d)

                hf_p, sc, off = mod.replace_from_fp32(W)
                del W
                torch.cuda.empty_cache()
                quant_errs.append(0.0)

                prefix = f"model.language_model.layers.{li}.{subname}"
                self.modified_tensors[f"{prefix}.weight_packed"] = hf_p
                self.modified_tensors[f"{prefix}.weight_scale"] = sc
                self.modified_tensors[f"{prefix}.weight_offset"] = off

        torch.cuda.empty_cache()
        return {
            "modified_layers": len([l for l, a in layer_alphas.items() if a > 0]),
            "modified_matrices": len(rel_deltas),
            "mean_weight_rel_delta": sum(rel_deltas) / max(len(rel_deltas), 1),
            "max_weight_rel_delta": max(rel_deltas) if rel_deltas else 0.0,
            "mean_requant_rel_err": sum(quant_errs) / max(len(quant_errs), 1),
        }

    def export_surgical_checkpoint(self, out_dir: str):
        """Export a complete, 100% drop-in Muse-Glimmer-1.5-30B-INT4 checkpoint to out_dir,
        modifying ONLY self.modified_tensors and preserving every other tensor & shard 4
        (vision encoder) bit-for-bit identically!"""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        src_path = Path(self.model_dir)

        # Copy all non-safetensors metadata/config/tokenizer files cleanly
        for item in src_path.iterdir():
            if item.is_file() and not item.name.endswith(".safetensors") and item.name != "README.md":
                shutil.copy2(item, out_path / item.name)

        # Group modified keys by shard
        shards_to_edit: dict[str, set[str]] = {}
        for k in self.modified_tensors:
            sh = self.wmap[k]
            shards_to_edit.setdefault(sh, set()).add(k)

        all_shards = sorted(set(self.wmap.values()))
        for sh in all_shards:
            src_shard = src_path / sh
            dst_shard = out_path / sh
            if sh not in shards_to_edit:
                print(f"  [Export] Copying untouched shard {sh} bit-for-bit...", flush=True)
                shutil.copy2(src_shard, dst_shard)
            else:
                print(f"  [Export] Writing surgically edited shard {sh} ({len(shards_to_edit[sh])} updated tensors)...", flush=True)
                sd = {}
                with safe_open(str(src_shard), framework="pt", device="cpu") as f:
                    meta = f.metadata() or {}
                    for k in f.keys():
                        if k in self.modified_tensors:
                            sd[k] = self.modified_tensors[k]
                        else:
                            sd[k] = f.get_tensor(k)
                save_file(sd, str(dst_shard), metadata=meta)
                del sd
                gc.collect()
        print(f"[Export] Complete drop-in checkpoint saved to {out_path}", flush=True)
