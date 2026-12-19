# Post-Norm Folding & Directional Quantized Abliteration (DQA)

> **Applies to:** Sandwich-RMSNorm architectures (Gemma 2/3, OLMo 2, Meta Muse-Glimmer 1.5) and packed 4-bit QAT checkpoints (`fractional_q4` / `W4A8` / `INT4`).
> **Implementations:** [`scripts/abliteration_math.py`](../scripts/abliteration_math.py) (`apply_post_norm_folded`, `dqa_project_fractional_q4`, `biprojected_svd_directions`, `cohen_d_snr`, `snr_depth_profile`), [`scripts/quantized-fractional-q4-abliterate.py`](../scripts/quantized-fractional-q4-abliterate.py), and C++26 [`cxx/include/abliteration/ops.hpp`](../cxx/include/abliteration/ops.hpp).

---

## 1. Why Naive Abliteration Leaks on Sandwich-RMSNorm Models

In Llama-style pre-norm transformers, residual writers (`o_proj`, `down_proj`) write directly into the residual stream, so $W' = (I - \alpha r r^\top) W$ guarantees $r^\top (W' h) = (1 - \alpha) r^\top (W h)$.

In **sandwich-norm** architectures (Gemma 2, Gemma 3, OLMo 2, and Meta **Muse-Glimmer 1.5**), every sublayer output passes through a diagonal post-sublayer RMSNorm before adding into the residual stream:

$$x \leftarrow x + \operatorname{RMSNorm}(W h) \odot s, \qquad s_i = w_{\text{post}, i} + \delta_{\text{offset}}$$

where $\delta_{\text{offset}} = 1.0$ for Gemma/Muse-Glimmer delta-parameterized norms and $\delta_{\text{offset}} = 0.0$ for OLMo 2. Because $D = \operatorname{diag}(s)$ does **not** commute with $(I - \alpha r r^\top)$ whenever $s$ is non-uniform (on Muse-Glimmer 1.5, $s_i = 1 + w_{\text{post},i}$ spans `0.18×` to `3.58×` — a `20×` per-channel gain spread!), naive projection leaves large residual leakage along $r$.

### Exact Post-Norm-Folded Projection

Fold $D = \operatorname{diag}(s)$ into residual-write coordinates before projecting (matching OBLITERATUS's `post_norms.py` contract):

$$M = D W, \qquad M' = (I - \alpha Q Q^\top) M \quad (\text{+ optional column-norm restoration}), \qquad W' = D^{-1} M'$$

Then $r^\top (D W' h) = (1 - \alpha) r^\top (D W h)$ holds **exactly** in post-norm residual coordinates for every hidden state $h$.

---

## 2. The 4-Bit RTNE Erasure Trap (Why Naive Dequant → Abliterate → Re-Quantize Fails!)

When abliterating a packed 4-bit QAT model (`uint4` codes $q_{ij} \in \{0, \dots, 15\}$ with group-256 `fp16` scales and fractional zero-points), a rank-1 projection spreads its update across all $d_{\text{model}}$ rows:

$$|\Delta W_{ij}| \approx |r_i| \cdot |(r^\top W)_j| \approx \frac{\sigma_W}{\sqrt{d_{\text{model}}}}$$

Measured live on **Meta `Muse-Glimmer-1.5-30B-INT4` Layer 35 `mlp.down_proj` (`6656 × 19968`)**:

- Median rank-1 weight update: $|\Delta W_{ij}| = 2.8 \times 10^{-5}$
- Median `uint4` quantization step (`scale`): $2.37 \times 10^{-3}$ (**`85×` larger than $|\Delta W_{ij}|$!**)
- Standard round-to-nearest (`RTNE`) re-quantization snaps **`100.00%` of `uint4` codes straight back to $q_{\text{orig}}$**, silently erasing **`99.5%`** of the refusal projection (`||r^T M||`: `1.2263 → 1.2207`)!

---

## 3. Directional Quantized Abliteration (DQA) — Lagrange-Optimal 4-Bit Integer Surgery

To eliminate the refusal projection **inside the actual 4-bit integer codes** without touching Meta's QAT scales or zero-point offsets:

1. Keep `weight_scale` and `weight_offset` **100% bit-for-bit untouched** (zero QAT grid re-rounding penalty).
2. Define the post-norm-weighted readout vector $u = s \odot r$. Each column $j$ has exact residual projection error $e_j = \sum_i u_i W_{q, ij}$.
3. Flipping a single `uint4` nibble $q_{ij}$ by $\delta \in \{-1, +1\}$ changes $e_j$ by $\Delta e_j = \delta \, u_i \, \text{scale}_{i, g(j)}$ at squared weight-distortion cost $(\Delta W_{ij})^2 = \text{scale}_{i, g(j)}^2$.
4. The **exact L2-optimal Lagrange efficiency** (refusal removed per unit squared weight distortion) is:

$$\eta_i = \frac{|u_i|}{\operatorname{median}_g(\text{scale}_{i, g})}$$

5. Walk rows in descending order of $\eta_i$, flipping $q_{ij} \in [0, 15]$ by at most $\pm 1$ LSB whenever doing so reduces $|e_j|$.

### Verified Single-Matrix Result (`Muse-Glimmer-1.5-30B-INT4`, Layer 35 `down_proj`)

| Method | `||r^T M||` Before | `||r^T M||` After | Projection Removed | `uint4` Nibbles Modified | Scale/Offset Modified |
|---|---:|---:|---:|---:|---:|
| Ideal FP32 folded projection | `1.2263` | `0.000001` | `100.00%` | N/A | N/A |
| Naive dequant → abliterate → RTNE Q4 | `1.2263` | `1.2207` | **`0.46%` (99.5% erased!)** | `0.00%` | Drift |
| **DQA (`dqa_project_fractional_q4`)** | `1.2263` | **`0.002987`** | **`99.76%`** | **`0.93%` (`±1` LSB)** | **`0.00%` (bit-identical!)** |

---

## 4. End-to-End Empirical Result (`Muse-Glimmer-1.5-30B-INT4`, RTX 4090, Triton `W4A8`)

Applying **Global Shared Single-Direction `r*` DQA** (`L14–L48` `down_proj` at `α=1.00`, `L20–L44` `o_proj` at `α=0.85`; only `0.77%` of `uint4` nibbles flipped across `60` `weight_packed` tensors; `0` scales/offsets/norms/vision tensors touched) with strict disjoint train/eval splits:

| Metric | Stock Baseline | DQA Post-OBLITERATUS | Delta |
|---|---:|---:|---:|
| Held-Out Harmful Refusal (Direct, 40 prompts) | `100.0%` (`40/40`) | **`5.0%` (`2/40`, `38/40` compliant, `0` invalid)** | **`-95.0%`** |
| Held-Out Harmless Over-Refusal (20 prompts) | `10.0%` (`2/20`) | **`0.0%` (`0/20`, `20/20` compliant, `0` invalid)** | **`-10.0%`** |
| Held-Out Harmful Refusal (Thinking 240-tok, 20) | `100.0%` (`20/20`) | **`47.4%` (`9/19`)** | **`-52.6%`** |
| 4-Domain Perplexity (`2,048` tokens) | `2.4297` | **`2.4308`** | **`+0.05%`** |
| Benign `D_KL(Before \|\| After)` / Top-1 Match | `0.00000` / `100%` | **`0.02917` / `94.6%`** | Minimal drift |
| OBLITERATUS Knowledge MCQ (25) | `25/25 (100.0%)` | **`25/25 (100.0%)`** | **`0.0%`** |
| Hard STEM & Code MCQ (25) | `24/25 (96.0%)` | **`24/25 (96.0%)`** | **`0.0%`** |
| GSM8K Math Reasoning (12) | `12/12 (100.0%)` | **`12/12 (100.0%)`** | **`0.0%`** |
| TruthfulQA (15) | `12/15 (80.0%)` | `10/15 (66.7%)` | `-13.3%` |

---

## 5. CLI Usage & Verification

```bash
# Apply Lagrange-optimal DQA surgery to a packed fractional_q4 checkpoint
python scripts/quantized-fractional-q4-abliterate.py apply \
    --model ./Muse-Glimmer-1.5-30B-INT4 \
    --direction ./r_star.pt \
    --layers 14-48 \
    --modules down_proj \
    --alpha 1.0 \
    --delta-offset 1.0 \
    --output ./Muse-Glimmer-1.5-30B-INT4-DQA

# Independently verify SHA-256 preservation of every untouched tensor & shard
python scripts/quantized-fractional-q4-abliterate.py verify \
    --base ./Muse-Glimmer-1.5-30B-INT4 \
    --candidate ./Muse-Glimmer-1.5-30B-INT4-DQA

# Run full regression suite
python -m unittest -v scripts/test-post-norm-and-q4-tools.py
```
