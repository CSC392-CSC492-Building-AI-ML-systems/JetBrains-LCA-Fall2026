# Agentic API retrieval

The planner starts with the same normalized BM25 top-20 hints as the one-shot
control. It can make up to three searches, each returning up to ten library API
names, and append evidence under the same 8,000-byte budget. The saved run used
`Qwen/Qwen3.5-9B` on Together for both planning and generation.

## Final results

| Metric | Agentic | Matched BM25 RAG | Difference | 95% paired CI |
|---|---:|---:|---:|---:|
| ChrF | 0.347024 | 0.338556 | +0.008468 | [−0.001826, +0.018592] |
| API recall | 0.172537 | 0.174663 | −0.002126 | [−0.015179, +0.011537] |

Both arms completed all 150 tasks. The intervals resample 62 repositories
with 10,000 paired draws and include zero for both metrics. The planner made
232 requests, issued 81 searches, and added hints on 75 tasks. It recorded
108,605 prompt tokens, 6,301 completion tokens, and 155.07 seconds of summed
request time. The archive records resource use for the planner only.

- [Full matched comparison](results/agentic/together/Qwen--Qwen3.5-9B_s3_k10/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B/comparison/comparison.md)
- [Planner error analysis](results/agentic/together/Qwen--Qwen3.5-9B_s3_k10/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B/comparison/error_analysis.md)
- [Matched RAG control outputs](results/matched-rag/)

## Rebuild the saved reports

Use the [LBCG setup](../README.md#setup), then run from
`library_based_code_generation/`. The commands below use saved generations and
the test dataset. They write to a temporary directory so the published reports
stay available.

```bash
agent=agentic/results/agentic/together/Qwen--Qwen3.5-9B_s3_k10/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B
rag=agentic/results/matched-rag/together/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B
reports="$(mktemp -d)"

python -m src.evaluation.agentic_report "$agent" --rag-dir "$rag" --output-dir "$reports/paired"
python -m src.evaluation.agentic_errors "$agent" "$rag" --output-dir "$reports/planner"
python -m src.evaluation.error_analysis "$reports/planner" --output-dir "$reports/combined"
printf '%s\n' "$reports"
```

`agentic_errors` and `error_analysis` were rewritten after the runs from their saved
outputs, because the original scripts were not committed. They reproduce the saved
JSON files and the planner error report exactly. `error_analysis` writes the count
table of the [cross-experiment report](../error_evaluation/REPORT.md) to `counts.md`;
the report's text is not generated.

## Run fresh generations

Set `TOGETHER_API_KEY` and choose a fresh output directory. Use the same
directory for both arms to build a matched comparison. These commands make
Together API requests for uncached tasks.

```bash
python -m src.evaluation.agentic --provider together --model "Qwen/Qwen3.5-9B" --output-dir agentic/results/replication
python -m src.evaluation.agentic --provider together --model "Qwen/Qwen3.5-9B" --output-dir agentic/results/replication --arm matched-rag
```

Use `--limit 1` on both commands for a smoke test. Rerunning with identical
settings reuses saved generations. When both arms are available, the control
command writes the paired comparison in the agentic run's `comparison/`
directory.
