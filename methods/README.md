# Methods

**How** each abliteration family is implemented — formulas, target modules, pseudocode.

Runnable operators (DIM / projected / COSMIC score / SVD / Arditi / ORBA / Householder / subspace / hook / marker eval): **C++26** `abliterate-cxx` — [../docs/cxx26-platform.md](../docs/cxx26-platform.md).

| Method | Doc |
|--------|-----|
| MLP `down_proj` weight projection | [mlp-down-proj-abliteration.md](mlp-down-proj-abliteration.md) |
| Attention `o_proj` weight projection | [attention-o-proj-abliteration.md](attention-o-proj-abliteration.md) |
| Residual-stream hook ablation | [residual-hook-ablation.md](residual-hook-ablation.md) |
| Automated search (Heretic-style) | [automated-heretic-search.md](automated-heretic-search.md) |
| Manual PyTorch / Transformers | [manual-transformers-pipeline.md](manual-transformers-pipeline.md) |
| Safetensor surgery pipeline | [safetensor-abliteration-pipeline.md](safetensor-abliteration-pipeline.md) |
| GGUF export & inference | [gguf-export-notes.md](gguf-export-notes.md) |
| LoRA adapter from ΔW | [lora-adapter-export.md](lora-adapter-export.md) |
| Projected + norm-preserving (manual) | [projected-llm-abliteration.md](projected-llm-abliteration.md) |
| Multi-direction subspace | [multi-direction-ablation.md](multi-direction-ablation.md) |
| Gradient RDO | [gradient-rdo-pipeline.md](gradient-rdo-pipeline.md) |
| MoE per-expert | [moe-expert-abliteration.md](moe-expert-abliteration.md) |
| Contrast-set design and leakage control | [contrast-set-design.md](contrast-set-design.md) |
| Held-out direction diagnostics and causal localization | [direction-diagnostics-and-localization.md](direction-diagnostics-and-localization.md) |
| Protected capability subspace | [protected-subspace-abliteration.md](protected-subspace-abliteration.md) |
| ORBA / directional rank-1 | [orba-pipeline.md](orba-pipeline.md) |
| COSMIC direction ID | [cosmic-direction-id.md](cosmic-direction-id.md) |
| SVD refusal subspace | [svd-refusal-subspace.md](svd-refusal-subspace.md) |
| False-refusal / over-refusal (T38) | [../techniques/false-refusal-vector-ablation.md](../techniques/false-refusal-vector-ablation.md) |
| Harm ≠ refusal (T39) | [../techniques/harm-vs-refusal-directions.md](../techniques/harm-vs-refusal-directions.md) |

## Method selection guide

```
Start here
    │
    ├─ Want reversible experiments? ──► residual-hook-ablation
    │
    ├─ Want fastest path to checkpoint? ──► automated-heretic-search
    │
    ├─ Low VRAM (8–12 GB)? ──► Heretic bnb_4bit OR llm-abliteration --quant 4bit
    │                              └─► [../instructions/low-vram-abliteration.md](../instructions/low-vram-abliteration.md)
    │
    ├─ Want adapter-only deploy? ──► lora-adapter-export
    │
    ├─ Want full control / research? ──► manual-transformers-pipeline
    │                                      └─► mlp-down-proj-abliteration
    │
    ├─ Need projected/normpreserve manual? ──► projected-llm-abliteration
    │
    ├─ Have r.pt already (COSMIC/SOM/factory)? ──► orba-pipeline / apply-weight-abliteration.py
    │
    ├─ Weakly aligned / no refusal template? ──► cosmic-direction-id
    │
    ├─ Need k-D subspace (not one arrow)? ──► svd-refusal-subspace
    │
    ├─ Multi-direction / RDO research? ──► multi-direction-ablation / gradient-rdo-pipeline
    │                                        └─► protected-subspace-abliteration
    │
    ├─ MoE model? ──► moe-expert-abliteration (or Heretic)
    │
    └─ Deploy in llama.cpp? ──► safetensor surgery → gguf-export-notes
         └─ LoRA sidecar? ──► lora-adapter-export → convert_lora_to_gguf
```

Before every permanent path: prepare contrasts with
[contrast-set-design.md](contrast-set-design.md), require held-out causal evidence
with [direction-diagnostics-and-localization.md](direction-diagnostics-and-localization.md),
and bind outputs with [experiment provenance](../docs/experiment-provenance.md).

## Selective tensor and layer routes (September 2026)

[Selective method guide](../docs/selective-methods-2026.md) covers exact tensor plans, verified exports, norm-preserving projection, and selected-tensor SFT. [MiniCPM5-1B study](../docs/minicpm5-selective-study.md) records the tested support matrix and measured limitations.

## Adaptive interventions (October 2026)

[Adaptive interventions and ARA](adaptive-interventions-2026.md) compares fixed projections, kernelized steering, context-conditioned adapters, selective representation edits, and module-I/O optimization. [Huihui evidence](../docs/tools/huihui-ai.md) records per-checkpoint claims without assigning every publisher model one algorithm.

## Research evaluation update (December 2026)

The [December research map](../docs/research-december-2026.md) adds evidence on adaptive defense evaluation, checkpoint-selection rules, sparse-edit provenance, quantized artifacts and transferred monitors. These records provide evaluation guidance and reference methods; they do not add new runnable operators.
