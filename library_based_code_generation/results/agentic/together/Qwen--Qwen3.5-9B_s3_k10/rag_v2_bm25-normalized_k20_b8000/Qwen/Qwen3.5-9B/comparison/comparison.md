# LBCG agentic evaluation

Generator `Qwen/Qwen3.5-9B`, planner `Qwen/Qwen3.5-9B`, 150 test tasks.

Initial retrieval uses `bm25` with `k=20` and a 8,000-byte API evidence budget. The planner can make 3 searches with up to 10 API names per search.

| Metric | Agentic | Matched RAG | Agent minus RAG | 95% paired CI |
|---|---:|---:|---:|---:|
| ChrF | 0.347024 | 0.338556 | +0.008468 | [-0.001826, +0.018592] |
| API_recall | 0.172537 | 0.174663 | -0.002126 | [-0.015179, +0.011537] |

Intervals use 10,000 paired bootstrap draws over 62 repositories with seed 42. Each draw keeps the tasks from a sampled repository together. Intervals are descriptive and unadjusted for multiple comparisons.

| Paired outcome | Improved | Tied | Declined |
|---|---:|---:|---:|
| ChrF | 86 | 7 | 57 |
| API_recall | 30 | 95 | 25 |

## Planner activity

| Measure | Count or total |
|---|---:|
| Tasks with traces | 150 / 150 |
| Model requests with usage | 232 / 232 |
| API searches | 81 |
| Tasks with APIs added | 75 |
| Reported prompt tokens | 108,605 |
| Reported completion tokens | 6,301 |
| Summed planner request seconds | 155.07 |
| Planner status `submitted` | 150 |

Saved traces contain planner usage and timing. Code-generator usage and timing are unavailable for this report.
