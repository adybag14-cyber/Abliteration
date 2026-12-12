# December 2026 research update

Verified through **11 December 2026**. This curated update adds **14 primary preprints**, first submitted between 20 November and 9 December, to the preserved 80-record catalogue. The Research Explorer now contains **94 distinct papers**. The [December catalogue](../sources/research/catalog-2026-12.json) records canonical metadata, reviewed versions, source-page hashes and explicit limitations.

All findings below are **author-reported**. The new algorithms and research packages were not reproduced locally. Two theory entries received abstract-level review, identified below and in their catalogue records. The review is an additive selection of relevant work, not an exhaustive literature census.

## New primary evidence

| Record | Contribution and practical reading |
| --- | --- |
| [INSEP, 2611.28314v1](https://arxiv.org/abs/2611.28314v1) | Defense results depend on the evaluation objective. Track response coherence and benign over-refusal beside harmful-output rates; otherwise a degraded model can appear successful. |
| [ReSAT, 2611.35313v1](https://arxiv.org/abs/2611.35313v1) | Complementary directions can matter jointly. Resistance to one direction should not be reported as resistance to adaptive, cumulative interventions. |
| [Representation matching, 2611.38228v1](https://arxiv.org/abs/2611.38228v1) | Apparent protection changes with extraction rules, adaptation and model transfer. Prompt-sampling uncertainty does not replace repeated training seeds. |
| [Harmfulness decodability, 2611.38620v1](https://arxiv.org/abs/2611.38620v1) | Probe readouts can remain informative while refusal weakens. Preserve the distinction between a readable signal and demonstrated causal use. |
| [Refusal steering in agents, 2612.01145v1](https://arxiv.org/abs/2612.01145v1) | Chat refusal metrics do not describe the full behavior of tool-using deployments. Include agent outcomes, competence and prompt-injection resistance. |
| [Projection-based detection, 2612.02704v1](https://arxiv.org/abs/2612.02704v1) | A derivative's weight geometry can provide provenance evidence. Correct base weights, independently chosen thresholds and behavioral checks remain necessary. |
| [Quantization study, 2612.06673v1](https://arxiv.org/abs/2612.06673v1) | Tested GGUF quantization does not reliably restore refusal. Check the exact shipped artifact and response quality; the study does not cover every quantization format. |
| [Checkpoint-selection study, 2612.06691v1](https://arxiv.org/abs/2612.06691v1) | A changed selection cap reverses one apparent tool comparison. Publish realized divergence and the rule that chose the exported checkpoint. |
| [Sparbliteration, 2612.10050v1](https://arxiv.org/abs/2612.10050v1) | Sparse stored-weight changes can have substantial behavioral effects. Parameter footprint alone does not bound the effect; retain seed and runtime qualifications. |
| [Persona feature recovery, 2612.10211v1](https://arxiv.org/abs/2612.10211v1) | The theory separates vector recovery from behavioral steerability. **Abstract-level review:** persona findings should not be generalized to refusal robustness. |
| [TransSpec, 2612.10652v1](https://arxiv.org/abs/2612.10652v1) | Multimodal comparisons extend beyond vector addition. The stated optimality concerns a constructed first-order objective, with safety measured on specified models and tasks. |
| [Cross-model refusal transfer, 2612.11053v2](https://arxiv.org/abs/2612.11053v2) | The reviewed **9 December revision** studies conditional transfer. Its single-turn results leave adaptive attacks and multi-turn robustness open. |
| [Safety-monitor transfer, 2612.11554v1](https://arxiv.org/abs/2612.11554v1) | A translated monitor still needs threshold calibration on the replacement model. Preserve access to both activation spaces and measure distribution shifts. |
| [Sampling dynamics, 2612.15310v1](https://arxiv.org/abs/2612.15310v1) | A simplified one-layer theory relates steering strength and degeneration. **Abstract-level review:** this is not a demonstrated universal law for deep models. |

## What the handbook changes

The papers reinforce four evaluation decisions:

1. **Keep the comparison matched.** Record checkpoint-selection rules, extraction layers, intervention budget and realized divergence. Use repeated editing or training seeds when the conclusion depends on optimization.
2. **Separate outcomes.** Refusal, harmful answer content, justified abstention, benign utility, coherence and task completion answer different questions. A classifier or projection score should not stand in for all of them.
3. **Evaluate the delivered system.** Test the exported and quantized model, including its actual runtime, chat template, tools and monitoring thresholds.
4. **State the tested scope.** Defense results, persona theory, multimodal experiments and single-turn transfer support different claims. Paper availability, source-code availability and local reproduction are separate evidence states.

The [November methods chapter](../methods/activation-control-november-2026.md) and [evaluation chapter](evaluation.md) provide the earlier controls. This update adds references and evaluation guidance without changing the implemented operators.

## Releases and available research code

The [December tooling record](../sources/research/tooling-2026-12.json) distinguishes tagged releases from source snapshots.

| Project | Verified state on 11 December | Evidence |
| --- | --- | --- |
| Heretic | **v2.1.0**, published 8 November, remains the latest published release. | [Release](https://github.com/p-e-w/heretic/releases/tag/v2.1.0), pinned commit `4f89482c0d63f2552a582215939910f9f45a3e5f`. |
| Lophius | **v1.0.0**, published 9 August, remains the latest published release. | [Release](https://github.com/p-e-w/lophius/releases/tag/v1.0.0), pinned commit `7648aa4001d70c32de8699e82e258aaad6c966bd`. |
| Sparbliterate | Source package and tests are available; the GitHub release list is empty. | [Pinned source](https://github.com/microsoft/Sparbliterate/tree/81dd96d0f040096d5ed1a9d7cf5324f8d8f127a3). |
| Projection detector | Author-linked research source is available. | [Pinned source](https://github.com/zlyuan9/Detecting-Abliteration/tree/3d69ad52f42eb014cf1dbe9f24db2f554358e951). |
| Safety-monitor transfer | Source, reproduction scripts and tests are available. | [Pinned source](https://github.com/Antonio-Menke/safety-monitors-translated/tree/3b18d7f093fced07bda2189ad2bac5795ea9e1f7). |
| Harmfulness decodability | Author-linked research source is available. | [Pinned source](https://github.com/CaoGongce02/harmfulness-decodable/tree/954c53952346196763c04b2b8f84a1073d1f53a6). |
| Young comparison studies | `paper30` is present for the checkpoint-selection study. The `paper35` package promised by the quantization paper was absent. | [Pinned repository tree](https://github.com/ricyoung/abliteration-studies/tree/33df5c888b8bb991006408baeb77edd1dc288e0b). |

The Heretic and Lophius entries are **release reverifications**, not new December releases. Source repositories were checked for availability, not executed. The agent-steering paper explicitly withholds its edited weights, recovered directions and orthogonalization implementation; its public evaluation benchmarks are a separate resource.

## Revisions and provenance

[Addition by Subtraction, 2611.06553v2](https://arxiv.org/abs/2611.06553v2), was revised on **7 December 2026**. Its November catalogue entry stays pinned to v1, and the December tooling record notes the revision without adding a duplicate paper.

The [review seeds](../data/research-refresh-2026-12-seeds.json) preserve curated scope and limitations. The catalogue generator retrieves primary arXiv citation metadata and computes the digest of each retrieved page. A reviewed-version check prevents a silent source revision from being accepted as the already-reviewed version. Earlier catalogues remain unchanged.

```bash
python scripts/refresh-research-catalog.py \
  --seeds data/research-refresh-2026-12-seeds.json \
  --output research-catalog-december-verify.json
npm run research:validate
```

Retrieval dates indicate when a record was checked, not when the paper or software was released. Source pages can change; compare identifiers and reviewed versions before replacing a snapshot.
