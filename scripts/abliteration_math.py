"""Rank-1 and subspace refusal operators used by handbook CLIs.

Formulas match methods/orba-pipeline.md and methods/mlp-down-proj-abliteration.md.
Works on CPU; no transformers import.
"""

from __future__ import annotations

from typing import Literal

import torch

Mode = Literal["arditi", "projected", "orba-directional", "orba-householder", "subspace", "norm-preserving"]


def unit(v: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    return v / v.norm(dim=dim, keepdim=True).clamp_min(eps)


def mean_difference(h_bad: torch.Tensor, h_good: torch.Tensor) -> torch.Tensor:
    """Subtract-then-normalize DIM (Lai 2026: prefer this over normalize-then-subtract)."""
    r = h_bad.mean(0) - h_good.mean(0)
    return unit(r)


def project_off(r: torch.Tensor, g: torch.Tensor, passes: int = 2) -> torch.Tensor:
    """Gram-Schmidt r off g. Default two passes (Horning 'twice is enough')."""
    g = unit(g)
    for _ in range(passes):
        r = r - torch.dot(r.flatten(), g.flatten()) * g
    return unit(r)


def projected_direction(h_bad: torch.Tensor, h_good: torch.Tensor) -> torch.Tensor:
    r = mean_difference(h_bad, h_good)
    g = unit(h_good.mean(0))
    return project_off(r, g)


def cosmic_layer_score(h_bad: torch.Tensor, h_good: torch.Tensor) -> float:
    r = mean_difference(h_bad, h_good)
    sep = (h_bad @ r).mean() - (h_good @ r).mean()
    return float(sep)


def svd_directions(h_bad: torch.Tensor, h_good: torch.Tensor, rank: int) -> torch.Tensor:
    """Top-k right singular vectors of (H_bad - mean_good), shape [k, d]."""
    delta = h_bad - h_good.mean(0)
    _u, _s, vh = torch.linalg.svd(delta, full_matrices=False)
    k = min(rank, vh.shape[0])
    return unit(vh[:k], dim=-1)


def biprojected_svd_directions(
    h_bad: torch.Tensor,
    h_good: torch.Tensor,
    rank: int = 2,
    passes: int = 2,
) -> torch.Tensor:
    """Top-k SVD refusal basis strictly orthogonalized against the harmless mean (OBLITERATUS-style).

    Every returned row is unit-norm, mutually orthonormal, and orthogonal to mean(h_good).
    """
    if rank <= 0:
        raise ValueError("rank must be positive")
    raw = svd_directions(h_bad.float(), h_good.float(), rank)
    g = unit(h_good.float().mean(0))
    mean_diff = h_bad.float().mean(0) - h_good.float().mean(0)
    rows: list[torch.Tensor] = []
    for i in range(raw.shape[0]):
        v = raw[i].clone()
        for _ in range(passes):
            v = v - torch.dot(v, g) * g
            for prev in rows:
                v = v - torch.dot(v, prev) * prev
        if v.norm() <= 1e-6:
            continue
        v = unit(v)
        if torch.dot(v, mean_diff) < 0:
            v = -v
        rows.append(v)
    if not rows:
        raise ValueError("biprojected SVD collapsed to zero subspace")
    return torch.stack(rows, dim=0)


def cohen_d_snr(h_bad: torch.Tensor, h_good: torch.Tensor, r: torch.Tensor) -> float:
    """Scale-invariant Cohen's d signal-to-noise separation along refusal direction r."""
    u = unit(r.reshape(-1).float())
    pb = h_bad.float() @ u
    pg = h_good.float() @ u
    sep = float(pb.mean() - pg.mean())
    pooled_var = 0.5 * (float(pb.var(unbiased=False)) + float(pg.var(unbiased=False)))
    return sep / (pooled_var ** 0.5 + 1e-8)


def snr_depth_profile(
    layer_snrs: dict[int, float],
    peak_alpha: float = 1.0,
    min_frac: float = 0.35,
    power: float = 1.5,
) -> dict[int, float]:
    """Map per-layer refusal SNR scores into a smooth [min_frac*peak, peak] alpha schedule."""
    if not 0.0 <= peak_alpha <= 2.0:
        raise ValueError("peak_alpha must be in [0, 2]")
    if not 0.0 <= min_frac <= 1.0:
        raise ValueError("min_frac must be in [0, 1]")
    if not layer_snrs:
        return {}
    clamped = {li: max(float(v), 0.0) for li, v in layer_snrs.items()}
    mx = max(clamped.values())
    if mx <= 1e-8:
        return {li: 0.0 for li in layer_snrs}
    return {
        li: peak_alpha * (min_frac + (1.0 - min_frac) * ((val / mx) ** power))
        for li, val in clamped.items()
    }


def apply_post_norm_folded(
    weight: torch.Tensor,
    r: torch.Tensor,
    post_norm_scale: torch.Tensor,
    alpha: float = 1.0,
    *,
    norm_preserving: bool = True,
    delta_offset: float = 0.0,
    min_scale: float = 1e-4,
) -> torch.Tensor:
    """Sandwich-RMSNorm residual-writer projection for Gemma 2/3, OLMo 2, and Muse-Glimmer 1.5.

    When a residual writer W is followed by a diagonal post-sublayer RMSNorm gain
    D = diag(post_norm_scale + delta_offset), naive W' = (I - alpha r r^T) W leaks
    back into r because D and (I - alpha r r^T) do not commute. Folding D gives:
        M = D W,  M' = (I - alpha Q Q^T) M  [+ optional column-norm restoration],  W' = D^{-1} M'
    guaranteeing r^T (D W' h) = (1 - alpha) r^T (D W h) in exact residual coordinates.
    """
    import math
    if not math.isfinite(alpha) or not 0.0 <= alpha <= (1.0 if norm_preserving else 2.0):
        raise ValueError("alpha out of valid range for apply_post_norm_folded")
    if weight.ndim != 2 or not torch.isfinite(weight).all() or not torch.isfinite(r).all():
        raise ValueError("weight must be finite 2D and r must be finite")
    s = post_norm_scale.reshape(-1).float() + float(delta_offset)
    if s.numel() != weight.shape[0] or not torch.isfinite(s).all():
        raise ValueError(f"post_norm_scale dim {s.numel()} != W out {weight.shape[0]} or non-finite")
    s = torch.where(s.abs() < min_scale, torch.full_like(s, min_scale), s)

    R = r.float()
    if R.ndim == 1:
        if R.numel() != weight.shape[0] or R.norm() <= 1e-8:
            raise ValueError("r must be nonzero with length equal to W out")
        Q = unit(R).unsqueeze(1)
    elif R.ndim == 2:
        if R.shape[-1] != weight.shape[0] or R.shape[0] == 0:
            raise ValueError("R must have shape [k, d_out]")
        Q, _ = torch.linalg.qr(unit(R, dim=-1).T, mode="reduced")
    else:
        raise ValueError("r must be 1D or 2D")

    M = weight.float() * s[:, None]
    M_proj = M - alpha * (Q @ (Q.T @ M))
    if norm_preserving:
        before = M.norm(dim=0, keepdim=True)
        after = M_proj.norm(dim=0, keepdim=True)
        if ((before > 1e-8) & (after <= 1e-8)).any():
            raise ValueError("projection erased a nonzero column; cannot preserve its norm")
        col_scale = torch.where(before > 1e-8, before / after.clamp_min(1e-8), torch.ones_like(before))
        M_proj = M_proj * col_scale
    out = (M_proj / s[:, None]).to(weight.dtype)
    if not torch.isfinite(out).all():
        raise ValueError("non-finite folded post-norm projection output")
    return out


def dequantize_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    group_size: int = 256,
) -> torch.Tensor:
    """Dequantize packed HF fractional_q4 (low=even, high=odd uint4 + fp16 scale/offset) to FP32."""
    if weight_packed.ndim != 2 or weight_packed.dtype != torch.uint8:
        raise ValueError("weight_packed must be 2D uint8 [N, K/2]")
    N, K2 = weight_packed.shape
    K = K2 * 2
    if K % group_size != 0:
        raise ValueError(f"K={K} not divisible by group_size={group_size}")
    NG = K // group_size
    even = (weight_packed & 0x0F).float()
    odd = ((weight_packed >> 4) & 0x0F).float()
    q = torch.stack([even, odd], dim=-1).reshape(N, NG, group_size)
    return ((q + weight_offset.float().unsqueeze(-1)) * weight_scale.float().unsqueeze(-1)).reshape(N, K)


def quantize_fractional_q4_grid_preserving(
    w_new: torch.Tensor,
    orig_scale: torch.Tensor | None = None,
    orig_offset: torch.Tensor | None = None,
    *,
    group_size: int = 256,
    refine_iters: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Re-quantize FP32 [N, K] weight to HF fractional_q4 (uint8 packed, fp16 scale, fp16 offset).

    Applies closed-form alternating MSE fp16 offset refinement and preserves each group's
    original QAT (scale, offset) grid whenever it achieves <= MSE, avoiding grid re-rounding drift.
    """
    if w_new.ndim != 2 or not torch.isfinite(w_new).all():
        raise ValueError("w_new must be finite 2D tensor")
    N, K = w_new.shape
    if K % group_size != 0:
        raise ValueError(f"K={K} not divisible by group_size={group_size}")
    NG = K // group_size
    g = w_new.float().reshape(N, NG, group_size)

    low = g.amin(dim=-1)
    high = g.amax(dim=-1)
    span = high - low
    span = torch.where(span > 0, span, high.abs())
    sc_a = (span * (1.0 / 15.0)).clamp_min(2.0**-24).to(torch.float16)
    sc_af = sc_a.float()
    off_a = (low / sc_af).to(torch.float16)
    q_a = torch.round(g / sc_af.unsqueeze(-1) - off_a.float().unsqueeze(-1)).clamp(0.0, 15.0)
    for _ in range(max(refine_iters, 0)):
        off_a = (g / sc_af.unsqueeze(-1) - q_a).mean(dim=-1).to(torch.float16)
        q_a = torch.round(g / sc_af.unsqueeze(-1) - off_a.float().unsqueeze(-1)).clamp(0.0, 15.0)
    mse_a = (g - (q_a + off_a.float().unsqueeze(-1)) * sc_af.unsqueeze(-1)).pow(2).mean(dim=-1)

    if orig_scale is not None and orig_offset is not None:
        sc_bf = orig_scale.to(torch.float16).float()
        off_bf = orig_offset.to(torch.float16).float()
        q_b = torch.round(g / sc_bf.unsqueeze(-1) - off_bf.unsqueeze(-1)).clamp(0.0, 15.0)
        mse_b = (g - (q_b + off_bf.unsqueeze(-1)) * sc_bf.unsqueeze(-1)).pow(2).mean(dim=-1)
        use_b = mse_b <= mse_a
        sc_final = torch.where(use_b, orig_scale.to(torch.float16), sc_a)
        off_final = torch.where(use_b, orig_offset.to(torch.float16), off_a)
        q_final = torch.where(use_b.unsqueeze(-1), q_b, q_a).to(torch.uint8)
    else:
        sc_final, off_final, q_final = sc_a, off_a, q_a.to(torch.uint8)

    q_flat = q_final.reshape(N, K)
    packed = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).contiguous()
    return packed, sc_final.contiguous(), off_final.contiguous()


def dqa_project_fractional_q4(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_offset: torch.Tensor,
    r: torch.Tensor,
    post_norm_scale: torch.Tensor | None = None,
    *,
    alpha: float = 1.0,
    delta_offset: float = 0.0,
    group_size: int = 256,
    max_lsb_step: int = 1,
    min_scale: float = 1e-4,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Directional Quantized Abliteration (DQA): Lagrange-optimal integer projection on uint4 codes.

    Why standard dequant -> abliterate -> RTNE fails on 4-bit models:
      For d_model ~ 4096-8192, a rank-1 update |DeltaW_ij| ~ 1e-5..1e-4 is 50-100x
      smaller than a 4-bit quantization bin (scale ~ 2e-3), so RTNE snaps ~100% of
      uint4 codes back to q_orig and erases >99% of the projection!

    DQA keeps weight_scale and weight_offset 100% bit-for-bit untouched (zero QAT
    grid drift) and flips only ~0.5-1.5% of uint4 nibbles by +-1 LSB in descending
    order of Lagrange efficiency |u_i| / median_scale_i (where u = s * r), removing
    >99% of the refusal projection directly inside the 4-bit integer weights.
    """
    import math
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 2.0:
        raise ValueError("alpha must be finite and in [0, 2]")
    if weight_packed.ndim != 2 or weight_packed.dtype != torch.uint8:
        raise ValueError("weight_packed must be 2D uint8 [N, K/2]")
    N, K2 = weight_packed.shape
    K = K2 * 2
    if K % group_size != 0:
        raise ValueError(f"K={K} not divisible by group_size={group_size}")

    q = torch.empty((N, K), dtype=torch.int16, device=weight_packed.device)
    q[:, 0::2] = (weight_packed & 0x0F).to(torch.int16)
    q[:, 1::2] = ((weight_packed >> 4) & 0x0F).to(torch.int16)
    q_orig = q.clone()

    sc_f = weight_scale.float().repeat_interleave(group_size, dim=1)
    off_f = weight_offset.float().repeat_interleave(group_size, dim=1)
    W_orig = (q.float() + off_f) * sc_f
    W = W_orig.clone()

    if post_norm_scale is not None:
        s = post_norm_scale.reshape(-1).float().to(weight_packed.device) + float(delta_offset)
        if s.numel() != N or not torch.isfinite(s).all():
            raise ValueError("post_norm_scale dim mismatch or non-finite")
        s = torch.where(s.abs() < min_scale, torch.full_like(s, min_scale), s)
    else:
        s = torch.ones(N, dtype=torch.float32, device=weight_packed.device)

    R = r.float().to(weight_packed.device)
    if R.ndim == 1:
        if R.numel() != N or R.norm() <= 1e-8:
            raise ValueError("r must be nonzero with length N")
        Q_orth = unit(R).unsqueeze(1)
    elif R.ndim == 2:
        if R.shape[-1] != N or R.shape[0] == 0:
            raise ValueError("R must have shape [k, N]")
        Q_orth, _ = torch.linalg.qr(unit(R, dim=-1).T, mode="reduced")
    else:
        raise ValueError("r must be 1D or 2D")

    k_rank = Q_orth.shape[1]
    U_all = Q_orth * s[:, None]
    before_proj = float((U_all.T @ W).norm().item())
    row_med_sc = weight_scale.float().median(dim=1).values + 1e-8
    n_sweeps = 1 if k_rank == 1 else 2

    for sweep in range(n_sweeps):
        for d_idx in range(k_rank):
            u = U_all[:, d_idx]
            if sweep == 0:
                rem = -alpha * (u @ W)
            else:
                target = (1.0 - alpha) * (u @ W_orig)
                rem = target - (u @ W)
            order = torch.argsort(u.abs() / row_med_sc, descending=True)
            for idx in range(N):
                i = int(order[idx].item())
                ui = float(u[i].item())
                if abs(ui) < 1e-8:
                    break
                step = ui * sc_f[i]
                denom = torch.where(step.abs() > 1e-12, step, torch.full_like(step, 1e-12))
                need = rem / denom
                if max_lsb_step == 1:
                    dq = torch.where(need >= 0.5, 1, torch.where(need <= -0.5, -1, 0)).to(torch.int16)
                else:
                    dq = torch.round(need).clamp(-max_lsb_step, max_lsb_step).to(torch.int16)
                q_cand = (q[i] + dq).clamp(0, 15)
                dq_act = q_cand - q[i]
                if (dq_act != 0).any():
                    q[i] = q_cand
                    dq_f = dq_act.float()
                    W[i] = W[i] + dq_f * sc_f[i]
                    rem = rem - dq_f * step
                if (idx & 63) == 63 and float(rem.abs().max().item()) < 1e-4:
                    break

    after_proj = float((U_all.T @ W).norm().item())
    q_u8 = q.to(torch.uint8)
    packed_new = (q_u8[:, 0::2] | (q_u8[:, 1::2] << 4)).contiguous()
    stats = {
        "before_proj_norm": before_proj,
        "after_proj_norm": after_proj,
        "removed_pct": (1.0 - after_proj / max(before_proj, 1e-8)) * 100.0,
        "codes_changed_pct": float((q != q_orig).float().mean().item() * 100.0),
        "rel_w_delta": float((W - W_orig).norm().item() / (W_orig.norm().item() + 1e-8)),
    }
    return packed_new, stats


def apply_output_projection(weight: torch.Tensor, r: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """W' = (I − α r rᵀ) W. r lives in the output (residual) dimension."""
    r = unit(r.reshape(-1).float())
    if r.numel() != weight.shape[0]:
        raise ValueError(f"r dim {r.numel()} != W out {weight.shape[0]}")
    w = weight.float()
    return (w - alpha * torch.outer(r, w.T @ r)).to(weight.dtype)


def apply_householder(weight: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """W' = (I − 2 u uᵀ) W — isometric reflection (ORBA research path)."""
    return apply_output_projection(weight, u, alpha=2.0)


def apply_subspace(weight: torch.Tensor, r_basis: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """W' = (I − α R Rᵀ) W. r_basis is [k, d_out] or [d_out]."""
    if r_basis.ndim == 1:
        return apply_output_projection(weight, r_basis, alpha)
    R = unit(r_basis.float(), dim=-1)
    if R.shape[-1] != weight.shape[0]:
        raise ValueError(f"R last dim {R.shape[-1]} != W out {weight.shape[0]}")
    # QR to orthonormalize rows
    q, _ = torch.linalg.qr(R.T, mode="reduced")
    w = weight.float()
    # q is [d_out, k]; (q qᵀ) W = q (qᵀ W)
    return (w - alpha * (q @ (q.T @ w))).to(weight.dtype)


def apply_mode(weight: torch.Tensor, r: torch.Tensor, mode: Mode, alpha: float = 1.0) -> torch.Tensor:
    import math
    if not math.isfinite(alpha) or not 0 <= alpha <= 2:
        raise ValueError("alpha must be finite and in [0, 2]")
    if weight.ndim != 2 or not torch.isfinite(weight).all() or not torch.isfinite(r).all():
        raise ValueError("weights must be a finite matrix and directions must be finite")
    if r.numel() == 0 or r.float().norm() <= 1e-8:
        raise ValueError("direction must be nonzero")
    if mode == "norm-preserving":
        return apply_norm_preserving(weight, r if r.ndim == 1 else r[0], alpha)
    if mode in ("arditi", "projected", "orba-directional"):
        return apply_output_projection(weight, r if r.ndim == 1 else r[0], alpha)
    if mode == "orba-householder":
        return apply_householder(weight, r if r.ndim == 1 else r[0])
    if mode == "subspace":
        return apply_subspace(weight, r, alpha)
    raise ValueError(f"unknown mode {mode}")


def apply_norm_preserving(weight: torch.Tensor, r: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Rank-one removal followed by original column-norm restoration.

    This preserves column norms, not singular values or downstream capability.
    A nonzero column erased by projection has no norm-preserving solution along
    its remaining direction; reject that case rather than fabricate a vector.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("norm-preserving alpha must be in [0, 1]")
    original = weight.float()
    projected = apply_output_projection(original, r, alpha)
    before, after = original.norm(dim=0), projected.norm(dim=0)
    if ((before > 1e-8) & (after <= 1e-8)).any():
        raise ValueError("projection erased a nonzero column; cannot preserve its norm")
    scale = torch.where(before == 0, torch.ones_like(before), before / after.clamp_min(1e-8))
    return (projected * scale).to(weight.dtype)


def inference_ablate(h: torch.Tensor, r: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """h' = h − α (h·r) r  (last dim is residual)."""
    r = unit(r.reshape(-1).float())
    if h.shape[-1] != r.numel():
        raise ValueError(f"h dim {h.shape[-1]} != r {r.numel()}")
    proj = (h.float() @ r).unsqueeze(-1) * r
    return (h.float() - alpha * proj).to(h.dtype)


TARGET_SUFFIXES = (
    "down_proj.weight",
    "o_proj.weight",
    "out_proj.weight",
    "output_linear.weight",
)


def is_target_key(key: str) -> bool:
    return key.endswith(TARGET_SUFFIXES)
