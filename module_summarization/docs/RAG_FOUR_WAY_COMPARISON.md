# Module summarization comparison

All four methods generated documentation for the same 216 tasks from 43 repositories using the GPT-4.1 mini snapshot. CompScore uses the same pinned Mistral judge, original 6,000-token judge context, and both presentation orders for every method.

| Method | Mean CompScore | Diagnostic ROUGE-L | Mean code tokens in final prompt | API input tokens | API output tokens | API cost (USD) | API request minutes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K prefix | 0.698315 | 0.113822 | 1,948 | 272,342 | 175,829 | 0.39 | 26.2 |
| 2K BM25 | 0.690909 | 0.114475 | 1,772 | 241,687 | 181,970 | 0.39 | 27.1 |
| 8K direct context | 0.721544 | 0.112306 | 7,203 | 868,581 | 226,458 | 0.71 | 30.1 |
| Agentic code search | 0.693622 | 0.118665 | 3,015 | 2,362,623 | 271,801 | 1.38 | 44.7 |

API request minutes sum the latency of requests with recorded responses. The agent totals include search and final writing. Two interrupted agent requests were retried. Their original reservations remain unresolved, so the table reports confirmed charges.

## Paired CompScore differences

Differences and intervals are in points on a 0–100 scale. The 95% intervals use 10,000 bootstrap draws of whole repositories, with seed 20261110.

| Comparison | Tasks | Mean difference | 95% interval | Wins / losses / ties |
| --- | ---: | ---: | ---: | ---: |
| 2K BM25 vs 2K prefix | 216 | -0.74 | [-2.76, +1.24] | 99 / 110 / 7 |
| 8K direct context vs 2K prefix | 216 | +2.32 | [+0.93, +4.28] | 120 / 89 / 7 |
| 8K direct context vs 2K BM25 | 216 | +3.06 | [+1.05, +5.67] | 110 / 97 / 9 |
| Agentic code search vs 2K prefix | 216 | -0.47 | [-2.15, +1.24] | 109 / 102 / 5 |
| Agentic code search vs 2K BM25 | 216 | +0.27 | [-2.30, +2.86] | 102 / 105 / 9 |
| Agentic code search vs 8K direct context | 216 | -2.79 | [-5.04, -1.04] | 91 / 119 / 6 |

## Sensitivity to development tasks

The sensitivity check excludes tasks 4, 11, 13, 37, 48, 49, 61, 91, 102, 160, 199, 212 from every arm. The primary comparison includes all 216 tasks.

| Comparison | Tasks | Mean difference | 95% interval | Wins / losses / ties |
| --- | ---: | ---: | ---: | ---: |
| Agentic code search vs 2K prefix | 204 | -0.40 | [-2.19, +1.51] | 103 / 96 / 5 |
| Agentic code search vs 2K BM25 | 204 | +0.06 | [-2.40, +2.53] | 97 / 98 / 9 |
| Agentic code search vs 8K direct context | 204 | -2.85 | [-5.05, -1.24] | 86 / 112 / 6 |

## Coverage and scoring environment

The agent averaged 4.79 tool calls and 4,333 returned code tokens per task. Search returned no code on tasks 0, 111, 114, 116, 169. The final response hit its output cap on task 73. These cases remain in the full comparison.

The new 864 judge evaluations took 15.8 minutes for 8K direct context and 15.6 minutes for the agent, including judge loading. The Delaware RTX A6000 used PyTorch 2.8.0 with CUDA 12.6 and FlashAttention 2.8.3.post2. The earlier 2K scores used PyTorch 2.11.0 with CUDA 12.8 on another RTX A6000. The judge weights, tokenizer revisions, precision, and scoring procedure match across the runs.

## Examples from the saved outputs

- **Task 4, OpenPype LDAP synchronization.** The 8K prefix missed the LDAP job API. The agent found code mentioning `session.call` and `SYNC_USERS_LDAP`, then documented the deprecated `session.delayed_job` call.
- **Task 49, statsmodels survival analysis.** The 8K prefix included `SurvfuncRight`, which its summary explained. The agent retrieved and discussed `PHReg`, leaving out the reference’s survival-function interface.
- **Task 199, scikit-learn supervised neural networks.** Agent search found `MLPClassifier` and `MLPRegressor` beyond the 8K prefix, and its summary covered both. It also covered `BernoulliRBM`, broadening the scope past supervised MLPs.

[Evaluation protocol](RAG_EVALUATION_PROTOCOL.md) · [2K run](../benchmark_results/paired-full-gpt41-mini-15055eac3076fca7/compscore_results.json) · [8K direct scores](../long_context/results/long-context-8k-full-ff1b80725edebf82/compscore_results.json) · [Agent scores](../agentic/results/agentic-8k-full-fbc31a6c0d568440/compscore_results.json)
