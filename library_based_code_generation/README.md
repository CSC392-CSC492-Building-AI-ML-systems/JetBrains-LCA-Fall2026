# Library-based code generation

This benchmark gives a model a natural-language task and asks it to generate a
Python program using a particular library. The original baselines use a plain
instruction or add the top 20 library API names ranked by BM25. Our experiments
compare retrievers, larger API-name lists, and a planner that can search for
additional names before generation. The saved comparisons cover all 150 tasks
in the test split.

## Start here

| Folder | Contents |
|---|---|
| [`plain/`](plain/results/) | Original instruction-only predictions |
| [`bm25/`](bm25/RESULTS.md) | Official top-20 baseline results, predictions, and replication configs |
| [`rag/`](rag/README.md) | Dense and hybrid retrieval experiments and the saved GPT-4.1 comparison |
| [`long_context/`](long_context/README.md) | API-list budget experiment, audit, and frozen run archive |
| [`agentic/`](agentic/README.md) | Planner and matched one-shot control results, with traces and paired intervals |
| [`error_evaluation/`](error_evaluation/REPORT.md) | Reference API error analysis across all three experiments |
| [`src/`](src/) and [`tests/`](tests/) | Model adapters, context selection, evaluation commands, and offline tests |

## Final results

| Experiment | Configuration | ChrF | API recall |
|---|---|---:|---:|
| GPT-4.1 saved RAG comparison | Plain | 0.455679 | 0.367891 |
| | Official BM25 top 20 | 0.452718 | 0.385235 |
| | Dense | 0.453783 | 0.374898 |
| | Hybrid | 0.451920 | 0.385701 |
| | Hybrid with normalized BM25 tokens | 0.450321 | 0.382718 |
| GPT-4.1 long-context comparison | Direct 8K | 0.460572 | 0.439834 |
| | Full API list | 0.457716 | 0.446413 |
| | BM25-selected 8K | 0.457057 | 0.470067 |
| Qwen3.5-9B matched comparison | One-shot BM25 RAG | 0.338556 | 0.174663 |
| | Agentic | 0.347024 | 0.172537 |

- **RAG.** Hybrid and official BM25 were close. The paired API-recall interval
  for hybrid versus BM25 included zero. The original retrieved hint lists are
  unavailable for the legacy RAG experiment. [Full RAG results](rag/evaluation/REPORT.md)
- **Long-context.** BM25-selected 8K had the highest API recall across the seven
  configurations. It exceeded direct 8K by 3.02 percentage points. The run
  recorded 1,050 predictions from 972 API responses. [Long-context results](long_context/RESULTS.md)
- **Agentic.** Versus matched one-shot RAG, ChrF rose 0.85 percentage points
  (95% paired interval −0.18 to +1.86) and API recall fell 0.21 points
  (−1.52 to +1.15). Both intervals include zero. [Agentic results](agentic/README.md)
- **Error analysis.** The agent surfaced 53 additional reference API
  occurrences across 33 tasks. The agent called 355 reference API occurrences
  in total versus 357 for its matched control. [Cross-experiment error report](error_evaluation/REPORT.md)

Compare configurations within each experiment. Models and settings differ
across experiments. ChrF measures similarity to reference code, and API recall
measures reference API name matches using the benchmark parser. Both scores are
averaged over tasks. The error report instead counts API occurrences. These
evaluations do not run the generated programs.

## Setup

Run the commands from the repository root in WSL or Linux. Python 3.11 is
compatible with the pinned baseline dependencies.

```bash
cd library_based_code_generation
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-replication.txt
python -m unittest discover -s tests -v
```

The 24 tests run offline. Saved evaluations load the Hugging Face test
dataset, so the first run may need network access or a local dataset file where
the runner supports one. For fresh generation, set `OPENAI_API_KEY` or
`TOGETHER_API_KEY` in your shell for the selected provider. Dense and hybrid
retrieval also use OpenAI embeddings. See the approach README for additional
dependencies and generation settings.

## Reproduce the saved evaluations

From `library_based_code_generation/` with the environment activated:

```bash
python -m src.evaluation.rag_analysis
python long_context/verify_results.py
python -m src.evaluation.long_context --evaluate-only --run-dir long_context/results/experiment
```

The [agentic README](agentic/README.md#rebuild-the-saved-reports) gives the
command for the paired report. These commands use existing predictions and make
no model calls. They rewrite a few saved report files (line endings and source
hashes, same scores) and add `evaluation_environment.json`; `git checkout -- .`
restores the rewritten files. `verify_results.py` prints `PASSED` and rewrites
its records only when given `--save`.

The scripts that generated the error tables under
[`error_evaluation/`](error_evaluation/REPORT.md) are not in this repository, so
those tables can be read but not rebuilt.

## Reproducible baseline replication

`baseline_replication.py` runs the official BM25 top-20 baseline with the
benchmark's prompts and metrics. For fresh runs it records the dataset revision,
source hashes, and package versions.

```bash
# Five-task smoke run
python baseline_replication.py --config bm25/configs/config_bm25_smoke.yaml

# Full test split for the six original models
python baseline_replication.py --config bm25/configs/config_bm25_full.yaml
```

The runner saves each model under `bm25/results/`. It resumes from cached
predictions, and `--evaluate-only` scores a completed replication run without
generation. The original scored artifacts and their provenance are listed in
[the BM25 results](bm25/RESULTS.md).

## Extend the benchmark

Implement new model adapters using [`ExampleGenerationModel`](src/models/example_generation_model.py).
The [metric implementations](src/metrics/) and [Tree-sitter parsing code](src/context/)
show how the evaluator extracts and scores generated API calls.
