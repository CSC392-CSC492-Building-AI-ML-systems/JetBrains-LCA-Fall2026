# CI builds repair

Given a failing GitHub Actions workflow, a model writes a patch for the marked
locations. We compare four ways of doing this on 68 cases with seeds 0, 1 and 2
(204 attempts each): a standard prompt, lean BM25 retrieval (RAG) from the failed
snapshot, long context, and an agent with tools.

## Results

| Approach | Valid patches / 204 | Mean edit F1 | Local CI Pass@1 (passes / 21) | Mean tokens / attempt |
| --- | ---: | ---: | ---: | ---: |
| Standard Qwen | 184 | 0.2811 | 19.0% (4/21) | 1,277 |
| Lean RAG | 183 | 0.2298 | **28.6% (6/21)** | 1,817 |
| Long context | 146 | 0.1916 | 0.0% (0/21) | 20,558 |
| Agentic | 104 | 0.2615 | 19.0% (4/21) | 9,070 |

Local CI Pass@1 runs the 7 workflows we could execute locally (3 seeds each); the
other 61 are unsupported, so there is no full-dataset pass rate. The patch writer
is `Qwen2.5-Coder-7B-Instruct` (4-bit, MLX); the agent uses it to plan and
`gpt-4.1-2025-04-14` to act, so its differences are not from the tools alone.
Full tables, comparison with the paper and failure analysis: [RESULTS.md](RESULTS.md).

## Layout

| Folder or file | What it contains |
| --- | --- |
| [`rag/`](rag/README.md) | BM25 retrieval over the failed snapshot, runner, saved Mistral results |
| [`baseline/`](baseline/README.md) | Baseline, long-context and agent runners, local CI evaluator, saved metrics |
| [`ci-builds-repair-benchmark/`](ci-builds-repair-benchmark/README.md) | Upstream benchmark harness (pushes to benchmark forks to run GitHub Actions; not used for our results) |
| [`RESULTS.md`](RESULTS.md) | All results |

## Check it on any machine (no model, no API key)

From the repository root with Python 3.11, on Linux or macOS:

```bash
python3.11 -m venv .venv-ci
source .venv-ci/bin/activate
python -m pip install -r ci-builds-repair/rag/requirements.txt
python -m unittest discover -s ci-builds-repair/baseline                    # 81 tests, 3 skipped
python -m unittest discover -s ci-builds-repair/rag                         # 5 tests
python -m unittest discover -s ci-builds-repair/ci-builds-repair-benchmark  # 2 tests
```

The published numbers can be read directly from
[`approach_comparison.csv`](baseline/results/approach_comparison.csv) and
[`published_metrics.json`](baseline/results/published_metrics.json).

## Generate new patches (Apple Silicon only)

Inference uses MLX, so it needs Apple Silicon with Metal access. With the
environment above, from the repository root:

```bash
python ci-builds-repair/rag/run_benchmark.py --ids 53                          # one-case trial
python ci-builds-repair/rag/run_benchmark.py --methods baseline --seeds 0 1 2  # full baseline
```

The first run downloads the model and the public repository snapshots. No GitHub
token is needed. `--methods`, `--dataset-file` and the other settings are listed
in the [RAG guide](rag/README.md). Auditing the historical runs also needs the
original run cache, which is not in the repository; see the
[baseline guide](baseline/README.md).
