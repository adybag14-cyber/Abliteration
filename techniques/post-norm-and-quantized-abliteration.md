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

## 5. Folding a rank-32 adapter into fractional_q4

On **Muse-Glimmer-1.5-30B-INT4**, RDQA-Fold raised mean LoRA subspace retention from **0.24% to 99.50%**. The same checkpoint had substantial error outside that subspace. The [experiment record](../data/benchmarks/muse-fractional-q4-rtx4090.json) includes CPU checks of the saved tensors, source hashes and extracts from the RTX 4090 decode logs. The CPU demos below use synthetic data.

### Residual Directional Quantized Folding (RDQA-Fold)

Let $\Delta = 0.92\,(\alpha/r)BA$, $D=\operatorname{diag}(\text{gain})$, $Q=\operatorname{orth}(DB)$ and $U=DQ$. Here $r=32$, $\alpha=64$ and each scale/offset pair covers 256 columns. For a deployed weight $\widehat W$, define the error $E=\widehat W-W-\Delta$. All norms below are Frobenius norms.

| Diagnostic | Definition | What it measures |
|---|---|---|
| Subspace retention | $1-\lVert U^\top E\rVert_F/\lVert U^\top\Delta\rVert_F$ | Agreement along the post-norm adapter directions. This can be negative. |
| `err/sig` | $\lVert E\rVert_F/\lVert\Delta\rVert_F$ | Total weight error relative to the intended update |
| Orthogonal error | $\lVert (I-P_B)E\rVert_F/\lVert\Delta\rVert_F$ | Error outside the column space of $B$, with $P_B$ its orthogonal projector in raw weight space |

[`rdqa_fold_fractional_q4`](../scripts/abliteration_math.py) starts with grid-preserving round-to-nearest-even (RTNE). It fixes the selected FP16 metadata and tracks $R=-U^\top E$. The joint block Gauss–Seidel solver drops redundant directions and orders candidate rows by direction magnitude divided by median row scale.

For each column and direction, a one-code step $v=\pm\text{scale}\,U_{i,:}$ must clear the `0.55`-step guard and have positive joint score $v^\top R_{:,j}-0.55\lVert v\rVert^2$. The margin above half a step discourages reversals. The block winner immediately updates **all** residual components. Three sweeps share a cumulative ±1 LSB budget per code relative to RTNE.

The reported median $|\Delta_{ij}|$ was `3.2e-5` against a typical step of `2.37e-3`, about **74 times larger**. The run notes report `err/sig = 4.09×` without specifying aggregation. An independent CPU comparison of the BF16 adapter, stock weights and saved `v2-cand92` fold across all 88 `o_proj` and `down_proj` matrices in layers 8–51 gave the following results.

| Aggregation | RTNE retention | RDQA-Fold retention | Total error / signal | Orthogonal error / signal |
|---|---:|---:|---:|---:|
| Mean of per-matrix ratios | 0.24% | **99.50%** | 3.97× | 3.94× |
| Norms pooled across matrices | — | — | 4.20× | 4.19× |

The mean relative weight change was 4.86%. The saved fold's metadata differed from independently recomputed CPU RTNE in 206 of 27,529,216 groups. The diagnostics use the bytes of each candidate. High directional retention alone gives little evidence of overall weight fidelity or task quality.

## 6. Native scale and offset fine-tuning (Q4-SO-FT)

Keep every nibble fixed. For $Y=XW^\top$, let $G=(dY)^\top X$ and $W_{ij}=(q_{ij}+o_{ig})s_{ig}$, where group $g$ contains column $j$. Summing within the group gives the exact derivatives at the forward metadata values.

$$\frac{\partial L}{\partial s_{ig}}=\sum_{j\in g}G_{ij}(q_{ij}+o_{ig}),\qquad
\frac{\partial L}{\partial o_{ig}}=s_{ig}\sum_{j\in g}G_{ij}$$

Use [`q4_scale_offset_reparam` and `q4_scale_offset_gradients`](../scripts/abliteration_math.py) with FP32 updates $s=s_0(1+u_s)$ and $o=o_0+u_o$. Round the forward metadata to FP16. The straight-through estimator (STE) treats rounding as the identity in backward, giving $d u_s=s_0\,d s$ and $d u_o=d o$. The reported ULP estimates were about `2.3e-6` for scale and `1.8e-5` for the offset contribution in weight units. Actual FP16 spacing varies with the exponent. For example, the scale spacing at `2.37e-3` is $2^{-19}$.

The [export check](../data/benchmarks/muse-fractional-q4-rtx4090.json) covered **55,058,432** FP16 scale and offset values on the 88 residual writers. The separate all-linear plan for layers 12–47 contains **136,101,888**. At blend 1, the saved delta matched **100.00%** of the exported FP16 metadata and all 176 optional BF16 norm tensors byte-for-byte. All 88 packed tensors matched stock. This gives **zero folding loss** relative to the rounded forward values and zero noise from ±1 LSB code flips. FP16 rounding and training error still exist.

## 7. Batch-one W4A8 decode on RTX 4090 (SM_89)

The CUDA C++ implementation replays CUDA Graphs with fused normalization, SwiGLU and quantization, 16:1 grouped-query attention, and `dp4a` GEMV with 128-bit `LDG.E.EF.128` streaming loads. [The two benchmark logs](../data/benchmarks/muse-fractional-q4-rtx4090.json) used distinct extension binaries. Each timed 128 greedy decode steps at `B=1`, including the final token readback and excluding prefill, capture and warm-up.

| Build | Starting context | Eager Triton (tok/s) | CUDA Graph (tok/s) | Paired speedup |
|---|---:|---:|---:|---:|
| v2 | 128 | 14.77 | 50.27 | 3.40× |
| v2 | 512 | 12.34 | 51.12 | 4.14× |
| v2 | 2,048 | 13.40 | 50.71 | 3.79× |
| L1XQ | 128 | 13.20 | 56.90 | 4.31× |
| L1XQ | 512 | 13.65 | 45.79 | 3.35× |
| L1XQ | 2,048 | 13.06 | 50.61 | 3.87× |

**Parity applies to v2 at short context.** From a 128-token prompt, v2 matched every FP32 logit bit-for-bit over 32 autoregressive steps (maximum absolute difference `0.0`) using a shared eager greedy prefix and independent KV caches. The short-context attention path covers lengths through 256. All timed runs matched generated IDs. The **56.9 tok/s** L1XQ build first differed in logits at step 7. The cited **50.3–56.9 tok/s** figures and **4.1×–4.3×** best speedups thus span different builds and contexts.

The reported effective bandwidth estimates were **860 GB/s** for decoder GEMV and **908 GB/s** for `lm_head`. Dividing packed bytes including metadata by v2's separately instrumented kernel times gives **853–857 GB/s** and **874–937 GB/s**, respectively. These rates exclude the rest of the decode step.

## 8. CLI Usage & Verification

The [Python math library](../scripts/abliteration_math.py) accepts unpacked `[N, K]` NumPy arrays or PyTorch tensors and `[N, groups]` metadata. Pass the **effective** post-norm gain, including the `+1` for delta norms. RDQA-Fold returns `(packed, scale, offset, stats)` in HF order, with the even column in the low nibble. The [C++26 reference](../cxx/include/abliteration/ops.hpp) exposes `rdqa_fold_step` for one ordered block and `q4_scale_offset_grad` for the grouped derivatives.

```bash
# Synthetic CPU checks. Neither command needs a model directory.
python scripts/quantized-fractional-q4-abliterate.py --demo-rdqa-fold
python scripts/quantized-fractional-q4-abliterate.py --demo-q4-so-grad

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
