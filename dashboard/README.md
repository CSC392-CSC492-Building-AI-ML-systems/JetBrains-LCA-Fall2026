# Long Code Arena Experiment Dashboard

A web dashboard for the project's experiments. It reads the results this repo's task folders already produce, lets you set up new evaluation runs, compares the baseline, RAG, long-context and agent approaches, and lists failures for analysis. The layout follows the Figma prototype in the project report.

```
dashboard/
  backend/    FastAPI app that reads results from the repo
  frontend/   React + TypeScript (Vite) single-page app
```

| Screen | What it shows |
| --- | --- |
| **Configure** | Setup checklist and a tree of every YAML config in the repo. Click one to load its task and model into the form. Pick the task, strategy, model and the settings for that strategy, then click **Launch evaluation** or **Save draft** (saves to `configs/drafts/`). |
| **Runs** | All runs. The selected run shows its stages, score, every recorded metric and setting, where it was read from, the evidence the model was given (when recorded), and its console. Queued and running runs refresh every 2 s. |
| **Compare** | For one task and one model, the newest completed run of each approach, with the change from that model's baseline. Below it, a leaderboard of every model on the task by approach. |
| **Failures** | The failure taxonomy from the report, with counts. Filter by task, approach, category or run. Failed CI jobs link to their GitHub Actions run. |

## Quick start

Needs Python 3.11+ and Node 18+. No API keys or GPU are needed to view the saved results.

```bash
# backend (from the repo root)
cd dashboard/backend
python -m venv .venv
.venv/Scripts/activate            # Windows; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload     # http://localhost:8000/docs

# frontend (second terminal)
cd dashboard/frontend
npm install
npm run dev                       # http://localhost:5173 (proxies /api to :8000)
```

To serve everything from one server, run `npm run build` in `frontend/`. FastAPI then serves `frontend/dist` at http://localhost:8000.

Tests: `cd dashboard/backend && pytest`.

## Where results come from

The backend reads results in two ways. Everything is re-read on each request, so new results show up without a restart.

### 1. Results the task folders already write (read-only)

Readers for these live in `backend/app/sources.py`.

| Task | Files read | What the dashboard shows |
| --- | --- | --- |
| Library-based code generation | `library_based_code_generation/{plain,bm25}/results/<model>/metadata.json`, `rag/results/<config>/<model>/metadata.json`, and the generated `<n>.py` files | One run per model folder. `bm25/` and `rag/` runs add ranked library names to the prompt, so they appear as **RAG**; `plain/` runs are **Baseline**. Score is API Recall; ChrF is kept as a second metric. |
| CI builds repair | any `jobs_results.jsonl` under `ci-builds-repair/` (plus `jobs_ids`, `jobs_invalid`, `jobs_awaiting` next to it) | One run per output folder. Score is the share of finished jobs whose CI passed, with pass rate by difficulty. Failed and invalid jobs are listed on Failures as "Not yet analysed". The fix function comes from the branch names (`__diff__` means `fix_apply_diff`, the oracle). |
| Module summarization | `module_summarization/data/**/summary.json` from `module_summarization/baseline/baseline_replication.py`, and `compscore_results.json` from `module_summarization/baseline/compscore_replication_eval.py` | One run per baseline prediction folder. Paired runs under `module_summarization/benchmark_results/` appear as separate prefix and BM25 entries, and the runs under `module_summarization/long_context/results/` and `agentic/results/` as the long-context and agent entries. The dashboard shows official CompScore as the score and ROUGE-L as a diagnostic. |

The other results are read from the summary file each task folder publishes, one run per approach:

| Task | File read | What the dashboard shows |
| --- | --- | --- |
| Project-level code completion | `project_level_code_completion/experiments/reports/final/final_experiment_table.md` | Exact match of path distance (baseline), RAG F, path distance with a 16K window (long context) and the 7B agent, with cost and run time |
| Bug localization | `bug_localization/long_context/RESULTS.md` and `agentic/RESULTS.md` | MAP of issue-only (baseline), 65k RAG, 65k direct context and the agent. The 8k conditions are only in the results files |
| Commit message generation | `commit_message_generation/replication_results/aggregate.json` | The baseline replication; score is chrF on a 0-1 scale |
| CI builds repair | `ci-builds-repair/baseline/results/approach_comparison.csv` | Local CI pass rate of the four approaches (the agent's patches are written by GPT-4.1) |

The repo currently holds 17 library-based code generation runs (7 plain, 7 BM25, 3 dense or hybrid), 4 module summarization, 4 project-level code completion, 4 bug localization, 4 CI repair and 1 commit message run, plus the JetBrains CI example output (`fix_apply_diff`, 150 of 194 finished jobs pass), which is labelled as an example. These summary runs have no per-instance failures, so the Failures screen lists only the CI example's.

### 2. Dashboard runs (`results/`)

Runs launched from the dashboard, and any pipeline that wants full control over what is shown, use one folder per run:

```
results/<run_id>/
  run.json         required: metadata, metrics, stages, evidence
  config.yaml      the exact config the run used
  log.txt          console output, one line per event
  failures.jsonl   one analysed failure per line
```

```json
{
  "id": "2026-10-04-rag-bug-localization",
  "task": "bug_localization",
  "approach": "rag",
  "model": "Qwen2.5-Coder-7B-Instruct",
  "repo_version": "long-code-arena@main",
  "status": "completed",
  "created_at": "2026-10-04T14:00:00+00:00",
  "settings": { "chunking": "file-aware", "top_k": 8 },
  "metrics": { "score": 0.58, "recall_at_5": 0.66 },
  "runtime_s": 47, "cost_usd": 0.09,
  "tokens": { "input": 112800, "output": 1880 },
  "instances": 150,
  "observation": "Relevant files retrieved",
  "stages": [{ "name": "Retrieve context", "status": "completed" }],
  "evidence": [{ "path": "src/auth/session.py", "kind": "both", "score": 0.91 }]
}
```

- `task` is one of `library_based_code_generation`, `project_level_code_completion`, `bug_localization`, `ci_builds_repair`, `commit_message_generation`, `module_summarization`.
- `approach` is one of `baseline`, `rag`, `long_context`, `agent`.
- `metrics.score` is the task's primary metric, and it is the value that Compare ranks on. Other metrics are kept and shown with the run.
- `status` is one of `queued`, `running`, `completed`, `failed`. A stage `status` is one of `waiting`, `running`, `completed`, `failed`, `skipped`.
- `evidence[].kind` is `retrieved` (given to the model), `expected` (in the gold answer but not given), or `both`.

Only `task` and `approach` are required, so a pipeline can begin by writing only scores.

`failures.jsonl`:

```json
{"instance_id": "bl-0007", "category": "reasoning", "summary": "Retrieved the config file but still produced a wrong repair.", "retrieved": ["config/ci.yml"], "expected": ["config/ci.yml"]}
```

`category` is one of `missing_context`, `irrelevant_context`, `cross_file`, `reasoning`, `incorrect_code`, `context_limit`, `uncategorized`. A failure may also carry a `url`.

## Launching runs

**Launch evaluation** creates `results/<run_id>/` containing `run.json` (status `queued`) and `config.yaml`. To execute the run as well, set `LCA_RUN_COMMAND` to your evaluation entry point. The command runs from the repo root with these environment variables:

| Variable | Value |
| --- | --- |
| `LCA_RUN_DIR` | the run folder; write `run.json`, `failures.jsonl` and so on here |
| `LCA_RUN_CONFIG` | path to the run's `config.yaml` |
| `LCA_RUN_ID` | the run id |

The command's stdout and stderr stream into `log.txt`, which the Runs console displays. It may update `run.json` while it runs (stage status, evidence, metrics). If it exits without setting a final status, the run is marked `completed` or `failed` according to the exit code.

To try the flow without a model:

```bash
LCA_RUN_COMMAND="python dashboard/backend/scripts/simulate_run.py" uvicorn app.main:app
```

## Configuration

| Env var | Default |
| --- | --- |
| `LCA_REPO_ROOT` | the repo root (two folders above `backend/`) |
| `LCA_RESULTS_DIR` | `$LCA_REPO_ROOT/results` |
| `LCA_CONFIGS_DIR` | `$LCA_REPO_ROOT/configs` (where drafts are saved) |
| `LCA_RUN_COMMAND` | unset (launched runs stay queued) |
| `LCA_READ_REPO_RESULTS` | `1`; set to `0` to show only `results/` |
| `LCA_CORS_ORIGINS` | `http://localhost:5173` |
| `LCA_FRONTEND_DIST` | `dashboard/frontend/dist` |

## API

Interactive docs are at `/docs`. Main endpoints:

`GET /api/meta` · `GET /api/runs` · `POST /api/runs` · `GET /api/runs/{id}` · `GET /api/runs/{id}/log?offset=` · `GET /api/compare?task=&model=` · `GET /api/failures?task=&approach=&category=&run_id=` · `GET /api/configs` · `POST /api/configs/drafts` · `GET /api/project-tree`
