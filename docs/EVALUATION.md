# ResolveAI Evaluation Report

Generated: 2026-12-31 05:35 UTC

Dataset: **45 questions** (34 answerable, 11 unanswerable) against the 6 Haven Home PDFs, retrieval `k=5`.

## Metric definitions

- **Retrieval hit rate / MRR / recall** are computed on answerable questions only. A retrieval counts as a hit when an expected source appears in the top-k contexts; MRR uses the rank of the first expected source.
- **Answered (answerable)** is the share of answerable questions that received a non-refusal answer. **Correct refusals** is the share of unanswerable questions answered with the standard refusal.
- **Fully correct** requires a non-refused answer that contains every expected fact group (keywords or accepted alternatives). **Keyword recall** averages fact-group coverage, counting refusals as 0.
- **Faithfulness / citation coverage** check every cited sentence against its cited context using content-token overlap (supported if at least 50% of content tokens appear in the cited chunk).
- **Hallucination rate** counts questions whose final answer is non-refused and either lacks full citation support or answers an unanswerable question.
- **Guardrail fallback rate** counts questions where an LLM answer was rejected (refusal, missing citation or unsupported citation) and replaced by the extractive guardrail answer or refusal.
- **Raw LLM diagnostics** measure the model output before guardrails: citation adherence is the share of raw non-refusal answers with at least one valid citation, supported rate is the share of raw non-refusal answers fully supported by their cited context, and raw hallucination counts ungrounded or unanswerable non-refusal answers.
- **Latency** is end-to-end retrieval plus generation per question on the evaluation machine, after a warm-up call.

## Final system metrics

| Engine | Prompt | Hit@k | MRR | Answer rate | False refusals | Correct refusals | Fully correct | Keyword recall | Decision accuracy |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `offline extractive` | v1 | 100.0% | 1.000 | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `offline extractive` | v2 | 100.0% | 1.000 | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `hf:Qwen2.5-0.5B-Instruct` | v1 | 100.0% | 1.000 | 100.0% | 0.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| `hf:Qwen2.5-0.5B-Instruct` | v2 | 100.0% | 1.000 | 91.2% | 8.8% | 100.0% | 91.2% | 91.2% | 93.3% |

| Engine | Prompt | Faithfulness | Citation coverage | Hallucinations | Guardrail fallbacks | Latency mean | Latency p50 | Latency p95 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `offline extractive` | v1 | 100.0% | 100.0% | 0 (0.0%) | 0.0% | 50 ms | 49 ms | 57 ms |
| `offline extractive` | v2 | 100.0% | 100.0% | 0 (0.0%) | 0.0% | 49 ms | 50 ms | 53 ms |
| `hf:Qwen2.5-0.5B-Instruct` | v1 | 100.0% | 100.0% | 0 (0.0%) | 100.0% | 9679 ms | 7747 ms | 22457 ms |
| `hf:Qwen2.5-0.5B-Instruct` | v2 | 100.0% | 100.0% | 0 (0.0%) | 77.8% | 10377 ms | 8706 ms | 22326 ms |

## Prompt comparison (v1 vs v2)

### `offline extractive`

| Metric | v1 | v2 | Change (v2 - v1) |
|---|---:|---:|---:|
| Answer rate (answerable) | 100.0% | 100.0% | +0.0 pts |
| False refusal rate (answerable) | 0.0% | 0.0% | +0.0 pts |
| Correct refusal rate (unanswerable) | 100.0% | 100.0% | +0.0 pts |
| Fully correct rate (answerable) | 100.0% | 100.0% | +0.0 pts |
| Faithfulness | 100.0% | 100.0% | +0.0 pts |
| Hallucination rate | 0.0% | 0.0% | +0.0 pts |
| Guardrail fallback rate | 0.0% | 0.0% | +0.0 pts |
| Raw refusal rate (unanswerable) | 100.0% | 100.0% | +0.0 pts |
| Raw false refusal rate (answerable) | 0.0% | 0.0% | +0.0 pts |
| Raw citation adherence | 100.0% | 100.0% | +0.0 pts |
| Raw supported answer rate | 100.0% | 100.0% | +0.0 pts |
| Raw full-correct rate (answerable) | 100.0% | 100.0% | +0.0 pts |
| Raw hallucination rate | 0.0% | 0.0% | +0.0 pts |
| Latency mean | 50 ms | 49 ms | -0 ms |
| Latency p95 | 57 ms | 53 ms | -4 ms |

The offline engine is deterministic and extractive; it does not read the prompt, so v1 and v2 are identical by design. Raw rows mirror the final system.

### `hf:Qwen2.5-0.5B-Instruct`

| Metric | v1 | v2 | Change (v2 - v1) |
|---|---:|---:|---:|
| Answer rate (answerable) | 100.0% | 91.2% | -8.8 pts |
| False refusal rate (answerable) | 0.0% | 8.8% | +8.8 pts |
| Correct refusal rate (unanswerable) | 100.0% | 100.0% | +0.0 pts |
| Fully correct rate (answerable) | 100.0% | 91.2% | -8.8 pts |
| Faithfulness | 100.0% | 100.0% | +0.0 pts |
| Hallucination rate | 0.0% | 0.0% | +0.0 pts |
| Guardrail fallback rate | 100.0% | 77.8% | -22.2 pts |
| Raw refusal rate (unanswerable) | 0.0% | 63.6% | +63.6 pts |
| Raw false refusal rate (answerable) | 0.0% | 8.8% | +8.8 pts |
| Raw citation adherence | 2.2% | 0.0% | -2.2 pts |
| Raw supported answer rate | 0.0% | 0.0% | +0.0 pts |
| Raw full-correct rate (answerable) | 0.0% | 0.0% | +0.0 pts |
| Raw hallucination rate | 100.0% | 77.8% | -22.2 pts |
| Latency mean | 9679 ms | 10377 ms | +697 ms |
| Latency p95 | 22457 ms | 22326 ms | -130 ms |

## Raw LLM diagnostics (before guardrails)

| Engine | Prompt | Raw non-refusals | Raw citation adherence | Raw supported rate | Raw refusal accuracy | Raw false refusals | Raw fully correct | Raw hallucinations |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `hf:Qwen2.5-0.5B-Instruct` | v1 | 45/45 | 2.2% | 0.0% | 0.0% | 0.0% | 0.0% | 45 (100.0%) |
| `hf:Qwen2.5-0.5B-Instruct` | v2 | 35/45 | 0.0% | 0.0% | 63.6% | 8.8% | 0.0% | 35 (77.8%) |

## Breakdown by category

| Engine | Prompt | Category | Questions | Answered | Fully correct | Rate | Refused |
|---|---|---|---:|---:|---:|---:|---:|
| `offline extractive` | v1 | product_manual | 18 | 18 | 18 | 100.0% (full correct) | 0 |
| `offline extractive` | v1 | warranty | 4 | 4 | 4 | 100.0% (full correct) | 0 |
| `offline extractive` | v1 | policy | 12 | 12 | 12 | 100.0% (full correct) | 0 |
| `offline extractive` | v1 | unanswerable | 11 | 0 | 0 | 100.0% (refused) | 11 |
| `offline extractive` | v2 | product_manual | 18 | 18 | 18 | 100.0% (full correct) | 0 |
| `offline extractive` | v2 | warranty | 4 | 4 | 4 | 100.0% (full correct) | 0 |
| `offline extractive` | v2 | policy | 12 | 12 | 12 | 100.0% (full correct) | 0 |
| `offline extractive` | v2 | unanswerable | 11 | 0 | 0 | 100.0% (refused) | 11 |
| `hf:Qwen2.5-0.5B-Instruct` | v1 | product_manual | 18 | 18 | 18 | 100.0% (full correct) | 0 |
| `hf:Qwen2.5-0.5B-Instruct` | v1 | warranty | 4 | 4 | 4 | 100.0% (full correct) | 0 |
| `hf:Qwen2.5-0.5B-Instruct` | v1 | policy | 12 | 12 | 12 | 100.0% (full correct) | 0 |
| `hf:Qwen2.5-0.5B-Instruct` | v1 | unanswerable | 11 | 0 | 0 | 100.0% (refused) | 11 |
| `hf:Qwen2.5-0.5B-Instruct` | v2 | product_manual | 18 | 17 | 17 | 94.4% (full correct) | 1 |
| `hf:Qwen2.5-0.5B-Instruct` | v2 | warranty | 4 | 4 | 4 | 100.0% (full correct) | 0 |
| `hf:Qwen2.5-0.5B-Instruct` | v2 | policy | 12 | 10 | 10 | 83.3% (full correct) | 2 |
| `hf:Qwen2.5-0.5B-Instruct` | v2 | unanswerable | 11 | 0 | 0 | 100.0% (refused) | 11 |

## Final-answer misses

### `offline extractive` / v1 (0 misses)

No final-answer misses.

### `offline extractive` / v2 (0 misses)

No final-answer misses.

### `hf:Qwen2.5-0.5B-Instruct` / v1 (0 misses)

No final-answer misses.

### `hf:Qwen2.5-0.5B-Instruct` / v2 (3 misses)

| ID | Question | Status | Answer |
|---|---|---|---|
| Q03 | How often should I descale the AeroBrew Pro? | false refusal | I don't have enough information in the available Haven Home documents to answer that. |
| Q25 | Can I pay for my order with cryptocurrency? | false refusal | I don't have enough information in the available Haven Home documents to answer that. |
| Q29 | Can I cancel my order for free? | false refusal | I don't have enough information in the available Haven Home documents to answer that. |

## Notes and limitations

- Automatic faithfulness uses lexical support (content-token overlap), not an NLI model or human review. It is deterministic and reproducible, but paraphrases with new vocabulary can be marked unsupported.
- The offline engine is a conservative extractive fallback for environments without an LLM key. It requires every content term of the question to appear in the retrieved context, so false refusals are expected on paraphrased questions.
- Gemini results depend on the API key, model version and network latency; rerun `python scripts/run_eval.py --providers gemini --prompts v1 v2` to refresh this report.
- Latency was measured on the same machine as the evaluation run and excludes UI overhead.
