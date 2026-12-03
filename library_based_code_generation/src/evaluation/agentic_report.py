"""Summarize saved agentic results and an optional matched one-shot RAG run."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from .rag_analysis import DATASET, paired_stats


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_trace(document):
    planner = document["planner"]
    turns = planner["turns"]
    return {
        "status": planner["status"],
        "planner_requests": len(turns),
        "searches": sum("apis" in turn.get("feedback", {}) for turn in turns),
        "added_apis": len(planner.get("added_apis", [])),
        "planner_prompt_tokens": sum(turn["usage"].get("input_tokens", 0) for turn in turns),
        "planner_completion_tokens": sum(turn["usage"].get("output_tokens", 0) for turn in turns),
        "requests_with_usage": sum(bool(turn["usage"]) for turn in turns),
        "planner_seconds": sum(turn["seconds"] for turn in turns),
    }


def rescore(directory, metadata):
    from ..metrics.chrf import ChrF
    from ..metrics.overlap import Overlap
    from .evaluate import evaluate

    saved = SimpleNamespace(name=lambda: directory.name, config=lambda: metadata)
    # Reuse benchmark extraction/scoring and require all generations to exist.
    evaluate(saved, [ChrF(), Overlap()], str(directory.parent), metadata["limit"],
             save_per_example=True, cached_only=True)


def build_report(agent_dir, rag_dir, output, limit=None, *, rescore_cached=False):
    tag = "" if limit is None else f"_limit{limit}"
    agent = read_json(agent_dir / f"metadata{tag}.json")
    rag = read_json(rag_dir / f"metadata{tag}.json") if rag_dir else None
    if rag:
        matched = ("split", "limit", "n_samples", "generator", "retrieval_mode", "k",
                   "bm25_tokenizer", "evidence_budget_bytes", "retrieval_version", "retrieval_source")
        mismatches = [key for key in matched if agent[key] != rag[key]]
        if mismatches:
            raise ValueError(f"Run settings differ for {', '.join(mismatches)}")

    scores_file = f"per_example_metrics{tag}.json"
    for directory, metadata in ((agent_dir, agent), (rag_dir, rag)):
        if directory and rescore_cached and not (directory / scores_file).exists():
            rescore(directory, metadata)
    agent_scores = read_json(agent_dir / scores_file) if (agent_dir / scores_file).exists() else []
    rag_scores = read_json(rag_dir / scores_file) if rag_dir and (rag_dir / scores_file).exists() else []
    by_index = {row["index"]: row for row in rag_scores}
    agent_by_index = {row["index"]: row for row in agent_scores}
    metrics = list(agent["metrics"])
    examples = []
    for i in range(agent["n_samples"]):
        trace = agent_dir / f"{i}.agent.json"
        row = {"index": i, "planner": summarize_trace(read_json(trace)) if trace.exists() else None}
        if i in agent_by_index:
            row["agentic"] = {metric: agent_by_index[i][metric] for metric in metrics}
        if i in by_index:
            row["matched_rag"] = {metric: by_index[i][metric] for metric in metrics}
        if "agentic" in row and "matched_rag" in row:
            row["delta"] = {metric: row["agentic"][metric] - row["matched_rag"][metric] for metric in metrics}
        examples.append(row)

    traces = [row["planner"] for row in examples if row["planner"] is not None]
    total_fields = ("planner_requests", "searches", "planner_prompt_tokens", "planner_completion_tokens",
                    "requests_with_usage", "planner_seconds")
    totals = {key: sum(trace[key] for trace in traces) for key in total_fields}
    totals["examples_with_additions"] = sum(trace["added_apis"] > 0 for trace in traces)
    totals["examples_with_traces"] = len(traces)
    totals["statuses"] = dict(Counter(trace["status"] for trace in traces))
    deltas = {metric: agent["metrics"][metric]["mean"] - rag["metrics"][metric]["mean"]
              for metric in metrics} if rag else {}
    paired = [row["delta"] for row in examples if "delta" in row]
    outcomes = {metric: dict(Counter("improved" if row[metric] > 0 else "declined" if row[metric] < 0 else "tied"
                                     for row in paired)) for metric in metrics} if paired else {}
    report = {"agentic": agent, "matched_rag": rag, "agent_minus_rag": deltas,
              "planner": totals, "paired_outcomes": outcomes}
    intervals = {}
    if paired:
        if len(paired) != len(examples):
            raise ValueError("Paired uncertainty requires scores for every selected task in both arms")
        from datasets import load_dataset

        dataset = load_dataset(DATASET, split=agent["split"])
        if agent["limit"] is not None:
            dataset = dataset.select(range(agent["limit"]))
        groups = list(dataset["repo_full_name"])
        if len(groups) != len(examples) or any(not isinstance(group, str) or not group for group in groups):
            raise ValueError("Repository identities must be available for all paired tasks")
        for row, group in zip(examples, groups):
            row["repository"] = group
        intervals = {metric: paired_stats([row[metric] for row in paired], groups) for metric in metrics}
        report["paired_bootstrap"] = {
            "unit": "repository", "repositories": len(set(groups)), "draws": 10000, "seed": 42,
            "metrics": intervals,
        }
    lines = [
        "# LBCG agentic evaluation", "",
        f"Generator `{agent['generator']}`, planner `{agent['planner']}`, "
        f"{agent['n_samples']} {agent['split']} tasks.", "",
        f"Initial retrieval uses `{agent['retrieval_mode']}` with `k={agent['k']}` "
        f"and a {agent['evidence_budget_bytes']:,}-byte API evidence budget. The planner can make "
        f"{agent['agent_max_searches']} searches with up to {agent['agent_search_k']} API names per search.", "",
        "| Metric | Agentic | Matched RAG | Agent minus RAG | 95% paired CI |", "|---|---:|---:|---:|---:|",
    ]
    for metric in metrics:
        control = f"{rag['metrics'][metric]['mean']:.6f}" if rag else "Pending"
        delta = f"{deltas[metric]:+.6f}" if rag else "—"
        ci = intervals[metric]["ci95"] if intervals else None
        bounds = f"[{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else "—"
        lines.append(f"| {metric} | {agent['metrics'][metric]['mean']:.6f} | {control} | {delta} | {bounds} |")
    if intervals:
        lines.extend(["", f"Intervals use 10,000 paired bootstrap draws over {len(set(groups))} repositories "
                      "with seed 42. Each draw keeps the tasks from a sampled repository together. "
                      "Intervals are descriptive and unadjusted for multiple comparisons."])
    if outcomes:
        lines.extend(["", "| Paired outcome | Improved | Tied | Declined |", "|---|---:|---:|---:|"])
        for metric, counts in outcomes.items():
            lines.append(f"| {metric} | {counts.get('improved', 0)} | {counts.get('tied', 0)} | {counts.get('declined', 0)} |")
    lines.extend([
        "", "## Planner activity", "",
        "| Measure | Count or total |", "|---|---:|",
        f"| Tasks with traces | {len(traces)} / {agent['n_samples']} |",
        f"| Model requests with usage | {totals['requests_with_usage']} / {totals['planner_requests']} |",
        f"| API searches | {totals['searches']} |",
        f"| Tasks with APIs added | {totals['examples_with_additions']} |",
        f"| Reported prompt tokens | {totals['planner_prompt_tokens']:,} |",
        f"| Reported completion tokens | {totals['planner_completion_tokens']:,} |",
        f"| Summed planner request seconds | {totals['planner_seconds']:.2f} |",
    ])
    for status, count in sorted(totals["statuses"].items()):
        lines.append(f"| Planner status `{status}` | {count} |")
    lines.extend(["", "Saved traces contain planner usage and timing. Code-generator usage and timing "
                  "are unavailable for this report."])
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for filename, data in (("comparison.json", report), ("per_example_metrics.json", examples)):
        (output / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("agent_dir", type=Path)
    parser.add_argument("--rag-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--rescore-cached", action="store_true")
    args = parser.parse_args()
    build_report(args.agent_dir, args.rag_dir, args.output_dir, args.limit, rescore_cached=args.rescore_cached)


if __name__ == "__main__":
    main()
