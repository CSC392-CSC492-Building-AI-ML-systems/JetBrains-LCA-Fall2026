# 🏟️ Long Code Arena Baselines

## Module summarization

This task asks a model to write a documentation page given an intent, a target filename, and relevant code supplied by the [Long Code Arena benchmark](https://huggingface.co/spaces/JetBrains-Research/long-code-arena). We extended the JetBrains baseline to compare how much code the model receives and how it selects that code.

## Repository layout

| Folder or file | What it contains | Origin |
| --- | --- | --- |
| [Baseline runners](baseline/) and [metrics](metrics.py) | OpenAI and Together.AI generation, baseline replication, and the original CompScore implementation | JetBrains baseline and team replication |
| [BM25 retrieval](bm25_retrieval/) | Code chunking, keyword ranking, and packing excerpts into the context budget | Team project |
| [Shared experiment pipeline](rag_pipeline/) | 2K prefix and BM25 generation, output validation, and CompScore preparation | Team project |
| [8K direct context](long_context/README.md) | Larger-prefix configuration, smoke run, and full results | Team project |
| [Agentic code search](agentic/README.md) | Search and read tools, generation runner, development artifacts, and full results | Team project |
| [Benchmark results](benchmark_results/) and [reports](docs/) | Saved 2K outputs, evaluation protocol, four-way comparison, and failure analysis | Team project |

## Final results

All four methods generated documentation for the same **216 tasks from 43 repositories** using GPT-4.1 mini (`gpt-4.1-mini-2025-04-14`) and a 2,000-token final output limit. CompScore uses the same pinned Mistral-7B judge for every method. The judge compares each prediction against the reference in both presentation orders and receives up to 6,000 tokens of the supplied code. [Evaluation protocol](docs/RAG_EVALUATION_PROTOCOL.md)

| Method | Code shown during generation | Mean CompScore / 100 | Change vs. 2K prefix | Generation API cost | Total API request time |
| --- | --- | ---: | ---: | ---: | ---: |
| 2K prefix | First 2,000 code tokens | 69.83 | — | $0.39 | 26.2 min |
| 2K BM25 RAG | Ranked chunks within 2,000 code tokens | 69.09 | −0.74 | $0.39 | 27.1 min |
| 8K direct context | First 8,000 code tokens | **72.15** | **+2.32** | $0.71 | 30.1 min |
| Agentic code search | Up to six search or read calls with an 8,000-token total tool-response code budget | 69.36 | −0.47 | $1.38 | 44.7 min |

**8K direct context scored highest.** Its gain over the 2K prefix was 2.32 points, with a 95% repository-bootstrap interval of +0.93 to +4.28. The BM25 and agentic comparisons against the baseline both had intervals that crossed zero. Costs cover confirmed generation API charges. Request time sums API call durations and includes tool-selection calls for the agent. [Four-way comparison](docs/RAG_FOUR_WAY_COMPARISON.md) · [Failure report](docs/MODULE_SUMMARIZATION_FAILURE_REPORT.md)

## Setup

Run commands from `module_summarization/`. Reading the saved reports and scored predictions requires no credentials or GPU. For offline retrieval, tests, or API generation, use Python 3.10 to 3.13 (the pinned `pyarrow` has no package for 3.14) and the lightweight pipeline dependencies.

```bash
cd module_summarization
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r rag_pipeline/rag_requirements.txt
```

For new runs, set the following paths in your shell. Use the archived benchmark test split and GPT-2 tokenizer to reproduce the full runs. The evaluation protocol records their SHA-256 fingerprints. [Benchmark dataset](https://huggingface.co/datasets/JetBrains-Research/lca-module-summarization) · [Evaluation protocol](docs/RAG_EVALUATION_PROTOCOL.md)

| Variable | Set it to |
| --- | --- |
| `RAG_DATA` | Local benchmark test split in Arrow format. The runner also accepts JSONL for custom runs. |
| `RAG_TOKENIZER` | Local GPT-2 `tokenizer.json` used for code budgets |
| `RAG_WORK_DIR` | Persistent run output and cache directory outside the checkout |
| `RAG_ENV_FILE` | Private env file containing `OPENAI_API_KEY`, required for paid generation if the key is absent from the shell |
| `RAG_LEDGER` | Persistent SQLite spending ledger shared by the paid experiments |

## Run and evaluate

### 2K prefix and BM25

The paired runner produces both methods in one run. Start with the five-task smoke config in offline retrieval mode.

```bash
python -m rag_pipeline.rag_replication --mode retrieve \
  --config rag_pipeline/rag_configs/smoke.json \
  --dataset "$RAG_DATA" --tokenizer "$RAG_TOKENIZER" \
  --output-root "$RAG_WORK_DIR" --cache-dir "$RAG_WORK_DIR/index_cache"
```

For paid generation, use `--mode generate` and add `--env-file "$RAG_ENV_FILE" --ledger "$RAG_LEDGER"`. To run all 216 tasks with the final paired settings, use [`full-gpt41-mini.json`](rag_pipeline/rag_configs/full-gpt41-mini.json). [Paired run guide](docs/RAG_IMPLEMENTATION.md) · [Saved 2K scores](benchmark_results/paired-full-gpt41-mini-15055eac3076fca7/compscore_results.json)

### 8K direct context and agentic search

The 8K arm uses the paired runner with its own prefix-only config. The agent uses a separate runner that searches the task-supplied code before writing the final summary. Both guides include smoke and full-run commands. [8K run guide](long_context/README.md) · [Agentic run guide](agentic/README.md)

### Tests and scoring

```bash
python -m unittest -v \
  rag_pipeline.tests.test_rag rag_pipeline.tests.test_rag_compscore \
  long_context.tests.test_long_context agentic.tests.test_agentic
```

The tests run locally without API keys or a GPU. The analyzer validates source provenance and reports diagnostic ROUGE-L. CompScore preparation also runs locally. To rerun the judge, use the pinned judge revisions and a Linux CUDA environment with access to the Llama-2 tokenizer. The saved full-run directories already contain predictions and completed scores for all four methods. [Scoring commands](long_context/README.md#analyze-and-score) · [GPU setup](docs/RAG_GPU_GUIDE.md) · [Dashboard setup](../dashboard/README.md)

### Original JetBrains baseline

The original runners use the separate Python 3.10 Poetry environment. Run `poetry install --no-root` from `module_summarization/` and configure the provider before running generation. [Baseline replication guide](baseline/BASELINE_REPLICATION.md)

```bash
poetry run python -m baseline.chatgpt --config baseline/configs/config_openai.yaml
poetry run python -m baseline.togetherai --config baseline/configs/config_together.yaml
```

Set the predictions directory in `baseline/configs/config_eval.yaml` before invoking the original scorer with `poetry run python metrics.py --config baseline/configs/config_eval.yaml`. [Evaluation config](baseline/configs/config_eval.yaml)
