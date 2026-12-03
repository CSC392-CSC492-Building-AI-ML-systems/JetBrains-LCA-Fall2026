"""Readers for the results the task folders of this repo already write.

Each reader turns one task's native output into ``LoadedRun`` objects so the
dashboard can show them next to runs launched from the dashboard itself
(``results/<run_id>/run.json``, see ``store.py``). Repo runs are read-only.

Formats read here:

library_based_code_generation/{plain,bm25}/results/<model path>/
library_based_code_generation/rag/results/<retrieval config>/<model path>/
    metadata.json   {"metrics": {"ChrF": {"mean": ..}, "API_recall": {"mean": ..}}, "name": ..}
    <n>.py          one generated program per dataset instance
    (``bm25/`` adds the top-20 BM25-ranked library names to the prompt, ``rag/`` the dense or hybrid ones.)

ci-builds-repair/**/jobs_results.jsonl  (+ jobs_ids / jobs_invalid / jobs_awaiting)
    one GitHub Actions job per line with its ``conclusion``; written by
    CIFixBenchmark.eval_dataset into its ``out_folder``.

module_summarization/data/**/summary.json  (+ optional CompScore json)
    written by baseline_replication.py and compscore_replication_eval.py.

module_summarization/{benchmark_results,long_context/results,agentic/results}/**/summary.json
    generation manifest, prediction records, analysis.json and CompScore results.

project_level_code_completion/experiments/reports/final/final_experiment_table.md  (part A)
bug_localization/{long_context,agentic}/RESULTS.md                                  (results tables)
commit_message_generation/replication_results/aggregate.json                        (three-seed averages)
ci-builds-repair/baseline/results/approach_comparison.csv                           (four approaches)
    one run per approach, read from the summary files each task folder publishes.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from itertools import chain
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from .models import Failure, RunRecord, Stage

log = logging.getLogger(__name__)

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "dist", "dashboard", "wandb"}


@dataclass
class LoadedRun:
    record: RunRecord
    failures: list[Failure] = field(default_factory=list)
    config_yaml: str | None = None
    log_lines: list[str] = field(default_factory=list)
    # set for dashboard runs, whose files are re-read on demand
    run_dir: Path | None = None


@dataclass(frozen=True)
class Source:
    id: str
    label: str
    path: str  # relative to the repo root
    read: Callable[[Path], list[LoadedRun]]


def _slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9.]+", "-", text).strip("-").lower()


def _mtime_iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).replace(microsecond=0).isoformat()


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("Skipping unreadable %s: %s", path, exc)
        return None


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                log.warning("Bad JSON line %s:%d", path, n)
    return rows


def _walk(root: Path, filename: str) -> Iterable[Path]:
    """Like ``root.rglob(filename)`` but never descends into SKIP_DIRS."""
    if not root.is_dir():
        return
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        if filename in filenames:
            yield Path(dirpath) / filename


def _rel(repo: Path, path: Path) -> str:
    return path.relative_to(repo).as_posix()


# ---- library-based code generation -------------------------------------------


def read_library_based(repo: Path) -> list[LoadedRun]:
    base = repo / "library_based_code_generation"
    runs = []
    found = [(family, base / family / "results") for family in ("plain", "bm25", "rag")]
    for family, root, meta_path in [(f, r, m) for f, r in found for m in _walk(r, "metadata.json")]:
        meta = _read_json(meta_path)
        if meta is None:
            continue
        run_dir = meta_path.parent
        parts = run_dir.relative_to(root).parts
        config = parts[0] if family == "rag" else None  # e.g. rag_hybrid_k20
        model = "/".join(parts[1:] if config else parts)
        name_parts = parts if family != "bm25" else ("bm25", *parts)
        retrieval = family != "plain"
        metrics_raw = meta.get("metrics", {})

        def mean(key: str) -> float | None:
            value = metrics_raw.get(key)
            value = value.get("mean") if isinstance(value, dict) else value
            return float(value) if isinstance(value, (int, float)) else None

        api_recall, chrf = mean("API_recall"), mean("ChrF")
        predictions = sum(1 for p in run_dir.glob("*.py") if p.stem.isdigit())
        approach = "rag" if retrieval else "baseline"
        if family == "plain":
            label, settings = "Instruction only", {"context": "instruction only"}
            observation = "Prompt has the instruction only"
        elif family == "bm25":
            label = "BM25 retrieval"
            settings = {"retrieval": "bm25", "context": "top-20 library method and class names", "query": "instruction"}
            observation = "Prompt adds the top-20 BM25-ranked library names"
        else:
            mode, k = meta.get("retrieval_mode", config), meta.get("k", 20)
            label = f"{str(mode).capitalize()} retrieval"
            if "normalized" in config:
                label += " (normalized)"
            settings = {"retrieval": mode, "context": f"top-{k} library method and class names", "query": "instruction"}
            observation = f"Prompt adds the top-{k} library names ranked by {mode} retrieval"
        rel = _rel(repo, run_dir)
        runs.append(
            LoadedRun(
                record=RunRecord(
                    id=f"lbcg-{_slug('-'.join(name_parts))}",
                    name=f"{label} · {model.split('/')[-1]}",
                    task="library_based_code_generation",
                    approach=approach,
                    model=model,
                    repo_version="lca-baselines",
                    status="completed",
                    created_at=_mtime_iso(meta_path),
                    settings=settings,
                    metrics={"score": api_recall, "api_recall": api_recall, "chrf": chrf},
                    instances=predictions,
                    observation=observation,
                    stages=[
                        Stage(name="Generate programs", status="completed", detail=f"{predictions} programs"),
                        Stage(name="Score (ChrF, API Recall)", status="completed"),
                    ],
                    source="library_based_code_generation",
                    source_path=rel,
                ),
                log_lines=[
                    f"> read {rel}/metadata.json",
                    f"> {predictions} generated programs in {rel}/",
                    f"> API Recall {api_recall:.4f}" if api_recall is not None else "> API Recall missing",
                    f"> ChrF {chrf:.4f}" if chrf is not None else "> ChrF missing",
                ],
            )
        )
    return runs


# ---- CI builds repair --------------------------------------------------------

_BRANCH_FN = re.compile(r"__(?P<fn>[a-z0-9_]+?)__id_\d+$")


def read_ci_builds_repair(repo: Path) -> list[LoadedRun]:
    runs = []
    for results_path in _walk(repo / "ci-builds-repair", "jobs_results.jsonl"):
        out = results_path.parent
        results = _read_jsonl(results_path)
        ids = _read_jsonl(out / "jobs_ids.jsonl")
        invalid = _read_jsonl(out / "jobs_invalid.jsonl")
        awaiting = _read_jsonl(out / "jobs_awaiting.jsonl")
        if not results:
            continue

        fns = {m.group("fn") for r in results if (m := _BRANCH_FN.search(r.get("branch_name", "")))}
        fn = fns.pop() if len(fns) == 1 else None
        fix_function = {"diff": "fix_apply_diff", "none": "fix_none"}.get(fn or "", fn)
        model = {"diff": "fix_apply_diff (oracle)", "none": "fix_none (no-op)"}.get(fn or "", fn or "unknown fix function")

        passed = [r for r in results if r.get("conclusion") == "success"]
        metrics: dict[str, float | None] = {
            "score": round(len(passed) / len(results), 4),
            "passed": len(passed),
            "finished_jobs": len(results),
        }
        for d in sorted({r.get("difficulty") for r in results if r.get("difficulty") is not None}):
            group = [r for r in results if r.get("difficulty") == d]
            metrics[f"pass_rate_difficulty_{d}"] = round(sum(r.get("conclusion") == "success" for r in group) / len(group), 4)

        rel = _rel(repo, out)
        run_id = f"ci-{_slug(rel.removeprefix('ci-builds-repair/'))}"
        failures = [
            Failure(
                run_id=run_id,
                task="ci_builds_repair",
                approach="baseline",
                instance_id=f"{r.get('repo_name')}#{r.get('id')}",
                category="uncategorized",
                summary=f"CI on {r.get('repo_name')} concluded '{r.get('conclusion')}' after the fix (difficulty {r.get('difficulty')}).",
                url=r.get("url"),
            )
            for r in results
            if r.get("conclusion") != "success"
        ] + [
            Failure(
                run_id=run_id,
                task="ci_builds_repair",
                approach="baseline",
                instance_id=f"{r.get('repo_name')}#{r.get('id')}",
                category="uncategorized",
                summary=f"Job for {r.get('repo_name')} was marked invalid and never produced a result.",
            )
            for r in invalid
        ]
        runs.append(
            LoadedRun(
                record=RunRecord(
                    id=run_id,
                    name=f"CI build repair · {model}",
                    task="ci_builds_repair",
                    approach="baseline",
                    model=model,
                    repo_version="LCA-CI-fix-benchmark",
                    # the benchmark has finished once results exist; leftovers are reported, not waited on
                    status="completed",
                    created_at=_mtime_iso(results_path),
                    settings={"fix_function": fix_function, "out_folder": rel},
                    metrics=metrics,
                    instances=len(ids) or len(results),
                    observation=("JetBrains example output, not a team result: " if "examples" in rel else "")
                    + f"{len(passed)} of {len(results)} finished builds pass"
                    + (f"; {len(invalid)} invalid" if invalid else "")
                    + (f"; {len(awaiting)} never finished" if awaiting else ""),
                    stages=[
                        Stage(name="Push fixed repos", status="completed", detail=f"{len(ids)} jobs sent"),
                        Stage(name="Run GitHub workflows", status="completed",
                              detail=f"{len(results)} finished" + (f", {len(awaiting)} never finished" if awaiting else "")),
                        Stage(name="Collect conclusions", status="completed",
                              detail=f"{len(invalid)} invalid" if invalid else None),
                    ],
                    source="ci-builds-repair",
                    source_path=rel,
                ),
                failures=failures,
                log_lines=[f"> read {rel}/"]
                + [
                    f"[{r.get('conclusion', '?'):>7}] {r.get('repo_name')} #{r.get('id')} (difficulty {r.get('difficulty')}) {r.get('url', '')}"
                    for r in results
                ],
            )
        )
    return runs


# ---- module summarization ----------------------------------------------------


def _read_paired_module_summarization(repo: Path, root: Path) -> Iterable[LoadedRun]:
    benchmark_root = root / "benchmark_results"
    long_context_root = root / "long_context" / "results"
    agent_root = root / "agentic" / "results"
    summaries = chain(
        _walk(benchmark_root, "summary.json"), _walk(long_context_root, "summary.json"),
        _walk(agent_root, "summary.json"),
    )
    for summary_path in summaries:
        summary = _read_json(summary_path)
        if not isinstance(summary, dict) or summary.get("mode") != "generate":
            continue
        manifest = summary.get("manifest")
        if not isinstance(manifest, dict):
            continue
        ids = manifest.get("original_ids")
        strategies = manifest.get("strategies")
        records = summary.get("records")
        if (
            not isinstance(ids, list)
            or not ids
            or not all(type(i) is int for i in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(strategies, list)
            or not isinstance(records, list)
        ):
            continue
        run_dir = summary_path.parent
        analysis = _read_json(run_dir / "analysis.json")
        diagnostics = analysis.get("strategies", {}) if isinstance(analysis, dict) else {}
        analysis_records = analysis.get("records", []) if isinstance(analysis, dict) else []
        score_file = _read_json(run_dir / "compscore_results.json")
        if (
            not isinstance(score_file, dict)
            or score_file.get("status") != "complete"
            or not isinstance(score_file.get("plan"), dict)
            or score_file["plan"].get("original_ids") != ids
        ):
            score_file = {}
        results = score_file.get("results", {})
        means = score_file.get("means", {})
        context_tokens = manifest.get("context_tokens")
        rel = _rel(repo, run_dir)
        expected_ids = set(ids)
        long_context = type(context_tokens) is int and context_tokens > 2000
        run_key = _rel(benchmark_root, run_dir) if benchmark_root in run_dir.parents else _rel(root, run_dir)
        for strategy, approach, label in (
            ("prefix", "baseline", "Prefix baseline"),
            ("bm25", "rag", "BM25 RAG"),
            ("agent", "agent", "Agentic code search"),
        ):
            if strategy not in strategies:
                continue
            if strategy == "prefix" and long_context:
                approach, label = "long_context", "Long direct context"
            completed_ids = {
                r["original_id"] for r in records
                if isinstance(r, dict) and r.get("strategy") == strategy
                and r.get("prediction_exists") is True and type(r.get("original_id")) is int
            }
            if completed_ids != expected_ids:
                continue
            model = manifest.get("model")
            # Pair historical alias requests with snapshot-pinned runs only when all
            # of this arm's predictions recorded the same returned model.
            if isinstance(analysis_records, list):
                reported = {
                    r["original_id"]: r.get("returned_model") for r in analysis_records
                    if isinstance(r, dict) and r.get("strategy") == strategy
                    and type(r.get("original_id")) is int
                }
                if reported.keys() == expected_ids and all(isinstance(value, str) and value for value in reported.values()):
                    returned_models = set(reported.values())
                    if len(returned_models) == 1:
                        model = next(iter(returned_models))

            scored = results.get(strategy, []) if isinstance(results, dict) else []
            score = means.get(strategy) if isinstance(means, dict) else None
            if (
                not isinstance(scored, list)
                or len(scored) != len(ids)
                or not all(isinstance(r, dict) and type(r.get("original_id")) is int for r in scored)
                or {r["original_id"] for r in scored} != expected_ids
                or type(score) not in (int, float)
                or not 0 <= score <= 1
            ):
                score = None
            stats = diagnostics.get(strategy) if isinstance(diagnostics, dict) else None
            rouge = stats.get("rouge_l_f1_diagnostic_mean") if isinstance(stats, dict) else None
            if type(rouge) not in (int, float) or not 0 <= rouge <= 1:
                rouge = None
            observation = (
                f"CompScore over {len(ids)} tasks" if score is not None
                else f"{len(ids)} predictions · CompScore pending"
            )
            if rouge is not None:
                observation += f" · diagnostic ROUGE-L {rouge:.4f}"
            yield LoadedRun(
                record=RunRecord(
                    id=f"ms-{_slug(run_key)}-{strategy}",
                    name=f"{label} · {context_tokens:,}-token budget" if type(context_tokens) is int else label,
                    task="module_summarization",
                    approach=approach,
                    model=model,
                    repo_version=manifest.get("dataset"),
                    created_at=_mtime_iso(summary_path),
                    settings={
                        "strategy": strategy,
                        "requested_model": manifest.get("model"),
                        "max_context_toks": context_tokens,
                        "scope": manifest.get("scope"),
                        "dataset_sha256": manifest.get("dataset_sha256"),
                    },
                    metrics={"score": score, "compscore": score, "rouge_l_f1_diagnostic": rouge},
                    instances=len(ids),
                    observation=observation,
                    stages=[
                        Stage(name="Generate documentation", status="completed", detail=f"{len(ids)} / {len(ids)}"),
                        Stage(name="Score with CompScore", status="completed" if score is not None else "waiting"),
                    ],
                    source="module_summarization",
                    source_path=rel,
                ),
                log_lines=[f"> read {rel}/summary.json", f"> {strategy}: {observation}"],
            )


def read_module_summarization(repo: Path) -> list[LoadedRun]:
    root = repo / "module_summarization"
    compscores = []
    for path in _walk(root, "compscore_results.json"):
        data = _read_json(path)
        if data and data.get("prediction_dir"):
            compscores.append(((root / data["prediction_dir"]).resolve(), data))

    runs = []
    for summary_path in _walk(root / "data", "summary.json"):
        s = _read_json(summary_path)
        if s is None or "num_predictions" not in s:
            continue
        pred_dir = summary_path.parent.resolve()
        comp = next((d for p, d in compscores if p == pred_dir), None)
        rouge = (s.get("rouge_l_f1") or {}).get("mean")
        missing = s.get("missing_prediction_indices") or []
        rel = _rel(repo, summary_path.parent)
        compscore = comp.get("compscore_mean") if comp else None
        runs.append(
            LoadedRun(
                record=RunRecord(
                    id=f"ms-{_slug(rel.removeprefix('module_summarization/data/'))}",
                    name=f"Module summarization · {s.get('model')} · {s.get('max_context_toks')} tokens",
                    task="module_summarization",
                    approach="baseline",
                    model=s.get("model"),
                    repo_version=s.get("dataset"),
                    status="completed",
                    created_at=_mtime_iso(summary_path),
                    settings={"strategy": s.get("strategy"), "max_context_toks": s.get("max_context_toks"),
                              "split": s.get("split")},
                    metrics={"score": compscore, "compscore": compscore, "rouge_l_f1_diagnostic": rouge},
                    instances=s.get("num_predictions"),
                    observation=(
                        f"CompScore over {comp.get('num_examples')} examples" if comp
                        else "CompScore not computed yet; ROUGE-L is a local diagnostic only"
                    ) + (f"; {len(missing)} predictions missing" if missing else ""),
                    stages=[
                        Stage(name="Generate documentation", status="completed",
                              detail=f"{s.get('num_predictions')} / {s.get('num_dataset_rows')}"),
                        Stage(name="Score with CompScore", status="completed" if comp else "waiting"),
                    ],
                    source="module_summarization",
                    source_path=rel,
                ),
                log_lines=[f"> read {rel}/summary.json"] + ([f"> CompScore {compscore:.4f}"] if compscore is not None else []),
            )
        )
    runs.extend(_read_paired_module_summarization(repo, root))
    return runs


# ---- published summaries of the team's experiments ----------------------------


def _number(text) -> float | None:
    try:
        return float(str(text).replace(",", ""))
    except ValueError:
        return None


def _table_rows(path: Path) -> list[list[str]]:
    """Cells of every markdown table row in ``path`` (headers and separators included)."""
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8").splitlines()
    return [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines if line.startswith("|")]


def _summary_run(repo: Path, path: Path, *, run_id: str, name: str, task: str, approach: str, model: str,
                 source: str, metrics: dict, observation: str, **fields) -> LoadedRun:
    rel = _rel(repo, path)
    score = metrics.get("score")
    return LoadedRun(
        record=RunRecord(
            id=run_id, name=name, task=task, approach=approach, model=model, status="completed",
            created_at=_mtime_iso(path), metrics=metrics, observation=observation, source=source, source_path=rel,
            stages=[Stage(name="Published result", status="completed", detail=rel)], **fields,
        ),
        log_lines=[f"> read {rel}", f"> {name}: score {score:.4f}" if score is not None else f"> {name}"],
    )


# (approach column, N column) of the final table -> dashboard approach
_PROJECT_ROWS = {
    ("path_distance", "1,753"): ("baseline", "Path distance, 1,753 tokens"),
    ("RAG F", "1,753"): ("rag", "RAG F, 1,753 tokens"),
    ("path_distance", "16K window"): ("long_context", "Path distance, 16K window"),
    ("7B planner agent (E5, add-only)", "1,753"): ("agent", "7B planner agent, 1,753 tokens"),
}


def read_project_level(repo: Path) -> list[LoadedRun]:
    path = repo / "project_level_code_completion" / "experiments" / "reports" / "final" / "final_experiment_table.md"
    runs = []
    for cells in _table_rows(path):
        if len(cells) != 8 or (cells[0], cells[1]) not in _PROJECT_ROWS:
            continue
        approach, label = _PROJECT_ROWS[(cells[0], cells[1])]
        score = _number(cells[2].split()[0])
        hours, usd = _number(cells[6]), _number(cells[7])
        runs.append(_summary_run(
            repo, path, run_id=f"plcc-{approach}", name=label, task="project_level_code_completion",
            approach=approach, model="codellama-7b", source="project_level_code_completion",
            metrics={"score": score, "exact_match": score, "tokens_per_line": _number(cells[3]),
                     "p50_seconds_per_line": _number(cells[4]), "p95_seconds_per_line": _number(cells[5])},
            observation=f"Exact match {cells[2]} over 8,676 lines; {cells[3]} tokens per line",
            runtime_s=None if hours is None else hours * 3600, cost_usd=usd, instances=224,
            settings={"dataset": "medium_context", "context": cells[1]},
        ))
    return runs


_BUG_CONDITIONS = {
    ("issue_only", "0"): ("baseline", "Issue only, no source"),
    ("rag", "65536"): ("rag", "BM25 RAG, 65k source budget"),
    ("direct", "65536"): ("long_context", "Direct long context, 65k source budget"),
}


def read_bug_localization(repo: Path) -> list[LoadedRun]:
    root = repo / "bug_localization"
    model = "gpt-4.1-2025-04-14"
    runs, seen = [], set()
    path = root / "long_context" / "RESULTS.md"
    for cells in _table_rows(path):
        key = (cells[0], cells[1]) if len(cells) > 3 else None
        # the first table covers all 50 issues; later tables are subsets
        if key not in _BUG_CONDITIONS or key in seen:
            continue
        seen.add(key)
        approach, label = _BUG_CONDITIONS[key]
        score, mrr, hit1 = (_number(cells[i]) for i in (2, 3, 4))
        runs.append(_summary_run(
            repo, path, run_id=f"bl-{approach}", name=label, task="bug_localization", approach=approach, model=model,
            source="bug_localization", metrics={"score": score, "map": score, "mrr": mrr, "hit_at_1": hit1},
            observation=f"MAP over 50 issues; source budget {cells[1]} tokens", instances=50,
            settings={"mode": cells[0], "source_token_budget": cells[1]},
        ))
    path = root / "agentic" / "RESULTS.md"
    table = {cells[0]: cells[1] for cells in _table_rows(path) if len(cells) == 2}
    if "MAP, full ranking" in table:
        score = _number(table["MAP, full ranking"])
        runs.append(_summary_run(
            repo, path, run_id="bl-agent", name="Agent, up to six tool calls", task="bug_localization",
            approach="agent", model=model, source="bug_localization",
            metrics={"score": score, "map": score, "mrr": _number(table.get("MRR", ""))},
            observation="MAP over 50 issues; 4,096-token initial source budget", instances=50,
            settings={"tool_call_budget": 6},
        ))
    return runs


def read_commit_messages(repo: Path) -> list[LoadedRun]:
    path = repo / "commit_message_generation" / "replication_results" / "aggregate.json"
    data = _read_json(path) if path.is_file() else None
    if not data or "chrf" not in data.get("mean", {}):
        return []
    mean = data["mean"]
    return [_summary_run(
        repo, path, run_id="cmg-baseline", name="CodeT5 baseline replication", task="commit_message_generation",
        approach="baseline", model=data.get("model", "unknown").split("/")[-1], source="commit_message_generation",
        # the evaluator reports chrF and BLEU on a 0-100 scale; the dashboard score is on 0-1
        metrics={"score": mean["chrf"] / 100, "chrf": mean["chrf"], "bleu": mean.get("bleu"),
                 "bertscore": mean.get("bertscore")},
        observation=f"Average of {len(data.get('seeds', []))} seeds over {data.get('num_examples_per_seed')} commits",
        instances=data.get("num_examples_per_seed"),
        settings={"seeds": data.get("seeds"), "device": data.get("device")},
    )]


_CI_ROWS = {
    "Standard Qwen": ("baseline", "Standard prompt"),
    "Lean RAG": ("rag", "Lean BM25 RAG"),
    "Long context": ("long_context", "Long context"),
    "Agentic total": ("agent", "Agent (Qwen planner + GPT-4.1)"),
}


def read_ci_comparison(repo: Path) -> list[LoadedRun]:
    path = repo / "ci-builds-repair" / "baseline" / "results" / "approach_comparison.csv"
    if not path.is_file():
        return []
    runs = []
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["approach"] not in _CI_ROWS:
                continue
            approach, label = _CI_ROWS[row["approach"]]
            passes, attempts = _number(row["local_ci_passes"]), _number(row["local_ci_attempts"])
            score = passes / attempts if passes is not None and attempts else None
            observation = f"Local CI: {row['local_ci_passes']} of {row['local_ci_attempts']} attempts pass"
            if approach == "agent":
                observation += "; GPT-4.1 writes the patch, so not a tools-only comparison"
            runs.append(_summary_run(
                repo, path, run_id=f"ci-team-{approach.replace('_', '-')}", name=label, task="ci_builds_repair",
                approach=approach, model="Qwen2.5-Coder-7B-Instruct", source="ci_builds_repair_comparison",
                metrics={"score": score, "mean_edit_f1": _number(row["mean_edit_f1"]),
                         "valid_submissions": _number(row["valid_submissions"]),
                         "mean_tokens_per_attempt": _number(row["mean_total_tokens_per_attempt"])},
                observation=observation, instances=68, runtime_s=_number(row["summed_generation_seconds"]),
                cost_usd=_number(row["estimated_api_usd"]), settings={"run_id": row["run_id"], "arm": row["arm"]},
            ))
    return runs


SOURCES: list[Source] = [
    Source("library_based_code_generation", "Library-based code generation results",
           "library_based_code_generation/results", read_library_based),
    Source("ci-builds-repair", "CI builds repair job results", "ci-builds-repair", read_ci_builds_repair),
    Source("module_summarization", "Module summarization baseline and benchmark outputs",
           "module_summarization", read_module_summarization),
    Source("project_level_code_completion", "Project-level code completion final table",
           "project_level_code_completion/experiments/reports/final", read_project_level),
    Source("bug_localization", "Bug localization results tables", "bug_localization", read_bug_localization),
    Source("commit_message_generation", "Commit message generation replication",
           "commit_message_generation/replication_results", read_commit_messages),
    Source("ci_builds_repair_comparison", "CI builds repair approach comparison",
           "ci-builds-repair/baseline/results", read_ci_comparison),
]
