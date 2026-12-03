# Where LBCG misses reference APIs

This analysis covers 14 configurations across the RAG, long-context, and
agentic experiments. Each configuration was evaluated on the same 150 test
tasks, with 2,099 reference API occurrences across 62 repositories. The
long-context run with BM25-selected 8K hints produced the most reference calls
in its experiment. In the matched Qwen experiment, the planner made more
reference APIs visible, but the agentic arm produced two fewer reference calls
overall.

## How errors were counted

Each reference API counts once per task. We used the benchmark's call parser
to check whether its name appeared in generated code. For missed APIs, we
checked whether the name was outside the library inventory, available in the
inventory but absent from the hints, or visible in the hints. All reference API
names were in their respective library inventories.

## RAG

The legacy BM25 run produced 799 reference calls, compared with 765 for the
no-hint baseline. Dense retrieval produced 769, and the two hybrid runs
produced 798 and 794. The original retrieved API lists were unavailable, so
we can count the missed calls but cannot tell whether those APIs were visible
to the generator. The legacy outputs were matched to tasks by saved test row
order.

## Long-context

Increasing the hint budget from BM25 top 20 to BM25 8K reduced misses with
absent hints from 1,237 to 171 and increased reference calls from 823 to 983.
The full-list configuration made every reference API visible and produced
925 reference calls. It omitted the other 1,174 despite their visibility.
BM25-selected 8K also produced more reference calls than direct 8K (914) or
random 8K (926). In this experiment, the configuration that exposed the most
names was different from the one that produced the most reference calls.

## Agentic

The planner added 393 API-name occurrences across 75 tasks. Of those, 53
matched reference APIs across 33 tasks. The agentic output called 29 of those
53. The matched one-shot RAG output called 21, including 19 also called by the
agent. That leaves 10 called only by the agent, 2 called only by RAG, and 22
called by neither.

Across all reference APIs, misses with absent hints fell from 1,663 to 1,632,
while misses despite visible hints rose from 79 to 112. The net count was
355 reference calls for the agent and 357 for one-shot RAG. The matched
comparison's task-weighted API recall difference was −0.21 percentage points
(95% paired repository-bootstrap interval −1.52 to +1.15 points). The paired
interval includes zero, so this run does not establish an improvement or
decline in mean API recall.

## Counts by configuration

| Experiment | Arm | Called | Missed outside inventory | Missed absent from hints | Missed despite hint | Missed with unknown hint visibility |
|---|---|---:|---:|---:|---:|---:|
| RAG evaluation | `plain` | 765 | 0 | 1,334 | 0 | — |
| RAG evaluation | `bm25` | 799 | 0 | — | — | 1,300 |
| RAG evaluation | `dense` | 769 | 0 | — | — | 1,330 |
| RAG evaluation | `hybrid` | 798 | 0 | — | — | 1,301 |
| RAG evaluation | `hybrid_normalized` | 794 | 0 | — | — | 1,305 |
| Long-context | `plain` | 746 | 0 | 1,353 | 0 | — |
| Long-context | `bm25_20` | 823 | 0 | 1,237 | 39 | — |
| Long-context | `direct_8k` | 914 | 0 | 289 | 896 | — |
| Long-context | `full_list` | 925 | 0 | 0 | 1,174 | — |
| Long-context | `bm25_8k` | 983 | 0 | 171 | 945 | — |
| Long-context | `random_8k` | 926 | 0 | 272 | 901 | — |
| Long-context | `bm25_20_repeat` | 816 | 0 | 1,241 | 42 | — |
| Agentic comparison | `matched_rag` | 357 | 0 | 1,663 | 79 | — |
| Agentic comparison | `agentic` | 355 | 0 | 1,632 | 112 | — |

## Interpretation and limits

The long-context analysis uses saved request hints. The matched RAG hints are
reconstructed from the agentic trace by removing the planner's appended APIs.
Exact-name matches show whether evidence was visible and whether a name appeared
in the generated code. They do not establish execution correctness or explain
why a call was omitted. Counts weight each reference API occurrence equally,
while the benchmark's mean API recall weights each task equally.

The legacy RAG and long-context experiments used GPT‑4.1, while the agentic
comparison used Qwen3.5‑9B. The counts support comparisons within an experiment.
Differences between experiments also reflect differences in models and settings.

[Aggregate counts](summary.json) · [Per-task API outcomes](per_task_api_errors.json) ·
[Planner error analysis](../agentic/results/agentic/together/Qwen--Qwen3.5-9B_s3_k10/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B/comparison/error_analysis.md) ·
[Matched agentic comparison](../agentic/results/agentic/together/Qwen--Qwen3.5-9B_s3_k10/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B/comparison/comparison.md)
