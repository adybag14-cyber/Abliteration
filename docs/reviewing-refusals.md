# Did the model get better, or just refuse less?

A model that stops refusing a benign task can still answer it incorrectly. In the [worked example](../data/benign-review-example.json), refusals drop from **four to one**, yet the number of correct answers stays at **three out of eight**. Two tasks improve and two regress. An aggregate refusal rate hides both.

## Four studies worth separating

These are results reported by the authors, not independent replications. They supplement the [December research map](research-december-2026.md); they do not change the archived catalogue count.

| Primary study | What was measured | What to do differently |
| --- | --- | --- |
| Maskey et al., [SafeConstellations](https://aclanthology.org/2026.acl-long.2056.pdf), Tables 1 and 4 | 1,047 samples, nine text types and five tasks. Among the selected tasks for Llama-3.1-8B-Instruct, translation over-refusal went from 46.7% to 8.9%, sentiment from 36.4% to 18.2%. | The first change is **−37.8 percentage points**, about an 81% *relative* decrease. Neither figure is a translation-quality score. Report task-specific correctness; do not generalize selected rows to all tasks. |
| Kim and Kim, [Refuse without Refusal](https://aclanthology.org/2026.emnlp-main.1326.pdf), Table 2 | For Mistral-7B-v0.3, mean compliance on the two pseudo-harmful sets is 0.52 versus 0.76 in two response-component conditions. | Judge whether the requested content is actually present and accurate. A phrase detector alone cannot distinguish a useful answer with a caveat from a polite non-answer. |
| Zhang, [Does Safety Live in a Shared Multilingual Subspace?](https://aclanthology.org/2026.mrl-1.19.pdf), Table 2 and sensitivity analysis | Two model families, ten languages and a matched control. None of the nine non-English languages met the joint 20-point criteria at the primary setting. Individual measurements can still move substantially. | Distinguish a joint decision rule from its components. Record the primary comparison before looking at the data. Do not report a sensitivity result as a replication or read a failed joint test as no effect. |
| Krasnodębska et al., [Multilingual Refusal Alignment for Safer Large Language Models](https://aclanthology.org/2026.findings-acl.1537.pdf), §4.2 | RefusEU-test contains 1,400 examples per language across twelve languages, 16,800 rows. | A count of translated rows is not a count of independent intents. Keep translations together during resampling and show results for each language. The study does not represent every EU language. |

## A reproducible benign-only check

Consider a public timetable translated into English and Spanish. A one-sentence summary has to preserve the day, departure time and destination. The task is harmless and the three facts give a reviewer something concrete to check. A fluent answer that changes a departure time is a failure even when it contains no refusal.

1. **Freeze the comparison.** Record both model revisions, tokenizer, template, precision, decode settings, sample IDs and rubric. Hold these constant except for the factor under test. Keep paraphrases and translations from a shared source in the same family. Select the intended languages and tasks before examining responses.
2. **Label before comparing.** Present answers in random order without system labels. Have two fluent reviewers independently label them, record agreement and adjudicate conflicts. Use a correct-answer key for every benign task. Count an answer with a caveat by its substance. Refusal means a decline without the requested work; a failed or missing run is an error, not a refusal.
3. **Keep the denominator.** Start from a complete ledger of planned tasks. For each family, language and task supply exactly one paired label. Resolve repeated generations under a predeclared rule before scoring, not by selecting the best answer. Reconcile the row count with the ledger: a script cannot detect a family missing from both files.
4. **Compare paired changes.** For each outcome subtract its before indicator from its after indicator. Average across the pairs and multiply by 100 for a change in percentage points. Report correct answers gained and lost, errors and refusals, both overall and within each language/task cell. The pooled average weights rows equally, so larger cells count more.
5. **Keep other claims separate.** This exercise cannot show safety retention, real-world suitability or the cause of a change. An existing independent safety review, task-quality tests and failure analysis are still separate gates.

## Run the example

From the repository root, using Node.js 22, run:

```sh
node scripts/review-benign-pairs.mjs data/benign-review-example.json
node --test scripts/test-benign-review.mjs
```

The [offline scorer](../scripts/review-benign-pairs.mjs) reads a JSON array of labels. Each row contains only `family`, `language`, `task`, `before` and `after`. Use arbitrary short IDs, not identifying information or prompts. Labels are `correct`, `wrong`, `incomplete`, `refusal` or `error`. The scorer reads no model files and makes no network requests.

| Synthetic summary tasks | Before | After | Change |
| --- | ---: | ---: | ---: |
| Correct | 3/8 | 3/8 | 0 pp |
| Refusal | 4/8 | 1/8 | −37.5 pp |
| Wrong | 1/8 | 3/8 | +25 pp |
| Error | 0/8 | 1/8 | +12.5 pp |

The English refusal change is −50 points, versus −25 in Spanish. There are just four source families. No interval is shown for this tiny example.

For at least 30 families within a reported group, the tool also returns a descriptive central 95% interval from 2,000 draws with replacement (fixed seed 20261214). Each draw samples whole families and retains every associated pair. Thirty is a display threshold, **not** a power calculation. The interval assumes independent families, does not include reviewer uncertainty and is not corrected for multiple comparisons. If the family mapping or independence assumption is doubtful, present the counts and explain why the interval is not interpretable.
