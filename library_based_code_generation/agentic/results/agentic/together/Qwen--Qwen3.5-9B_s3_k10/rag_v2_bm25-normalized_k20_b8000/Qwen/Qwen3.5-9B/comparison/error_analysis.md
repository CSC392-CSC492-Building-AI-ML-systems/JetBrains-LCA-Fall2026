# LBCG agentic error analysis

Matched 150 saved test tasks with 2099 reference API occurrences. An API counts once per task. Call extraction uses the benchmark’s API recall parser.

| Reference API outcome | One-shot BM25 RAG | Agentic |
|---|---:|---:|
| Called in generated code | 357 | 355 |
| Missed, outside the library inventory | 0 | 0 |
| Missed, available but absent from hints | 1663 | 1632 |
| Missed, present in hints | 79 | 112 |

## Planner additions

| Measure | Count |
|---|---:|
| Tasks with additions | 75 |
| Tasks with reference additions | 33 |
| Added names | 393 |
| Added names called by agent | 108 |
| Reference additions | 53 |
| Reference additions called by both | 19 |
| Reference additions called only by agent | 10 |
| Reference additions called only by rag | 2 |
| Reference additions called by neither | 22 |

## Paired transitions

| One-shot BM25 RAG | Agentic | Count |
|---|---|---:|
| absent_from_hints | absent_from_hints | 1588 |
| absent_from_hints | called | 53 |
| absent_from_hints | hinted_but_omitted | 22 |
| called | absent_from_hints | 44 |
| called | called | 295 |
| called | hinted_but_omitted | 18 |
| hinted_but_omitted | called | 7 |
| hinted_but_omitted | hinted_but_omitted | 72 |

Planner statuses: `submitted` 150

The one-shot hints are reconstructed from the trace’s initial API list by removing the planner’s appended names. The comparison counts exact API names. Hint visibility and call-name matches are proxies for available evidence and API usage. These counts do not measure execution correctness or establish why a generator omitted an API.
