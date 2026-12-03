"""Count missed reference APIs across the saved RAG, long-context and agentic runs (no model calls).

The original script was never committed. This version was written afterwards to reproduce the saved
``error_evaluation/summary.json`` and ``per_task_api_errors.json``. The text of
``error_evaluation/REPORT.md`` was written by hand around those counts; this script writes the count
table only, to ``counts.md``.

Run ``src.evaluation.agentic_errors`` first; its output folder is the argument here.
"""

import argparse
from collections import Counter
from pathlib import Path

from .agentic_errors import called_names, classify, load_rows, read_json, write_json
from .evaluate import extract_code
from .rag_analysis import ARMS, prediction_directory

LONG_CONTEXT_ARMS = ("plain", "bm25_20", "direct_8k", "full_list", "bm25_8k", "random_8k", "bm25_20_repeat")
NOTES = [
    "The legacy RAG predictions are aligned by saved test row order. The original retrieved API lists were "
    "unavailable, so in-inventory misses in those retrieval arms have unknown hint visibility.",
    "The long-context arm uses saved request hints. The matched RAG and agentic arms use the hint provenance "
    "verified in the agentic error analysis.",
    "Legacy RAG and long-context used GPT-4.1, while the matched agentic comparison used Qwen3.5-9B. Interpret "
    "differences within each experiment because settings also differ across experiments.",
    "Counts use exact call names and weight each reference API occurrence equally. The benchmark’s mean API "
    "recall weights each task equally. These diagnostics do not measure execution correctness.",
]


def records(rows, planner_dir, long_context_run):
    """Yield one record per (experiment, arm, task)."""
    def record(family, arm, index, outcomes):
        return {"family": family, "arm": arm, "index": index, "repository": rows[index]["repo_full_name"],
                "api_outcomes": outcomes}

    def sets(index):
        return set(rows[index]["unique_apis"]), set(rows[index]["project_defined_elements"])

    for arm, folder in ARMS.items():
        directory = prediction_directory(Path("."), folder)
        for index in range(len(rows)):
            reference, inventory = sets(index)
            called = called_names((directory / f"{index}.py").read_text(encoding="utf-8"))
            hints = set() if arm == "plain" else None
            yield record("RAG evaluation", arm, index, classify(reference, called, inventory, hints))
    for arm in LONG_CONTEXT_ARMS:
        for index in range(len(rows)):
            reference, inventory = sets(index)
            context = read_json(long_context_run / "arms" / arm / f"{index}.json")
            response = read_json(long_context_run / "requests" / f"{context['request_id']}.json")["response"]
            outcomes = classify(reference, called_names(extract_code(response)), inventory,
                                set(context["selected_apis"]))
            yield record("Long-context", arm, index, outcomes)
    tasks = read_json(planner_dir / "per_task_api_errors.json")
    for arm in ("matched_rag", "agentic"):
        for task in tasks:
            yield record("Agentic comparison", arm, task["index"], task[arm]["api_outcomes"])


def summarize(per_task, tasks):
    experiments = {}
    for item in per_task:
        counts = experiments.setdefault(item["family"], {}).setdefault(item["arm"], Counter())
        counts.update({name: len(apis) for name, apis in item["api_outcomes"].items()})
    first = next(iter(experiments))
    occurrences = sum(next(iter(experiments[first].values())).values())
    return {"tasks": tasks, "reference_api_occurrences": occurrences,
            "experiments": {family: {arm: dict(counts) for arm, counts in arms.items()}
                            for family, arms in experiments.items()},
            "notes": NOTES}


def table(summary):
    columns = ("called", "outside_inventory", "absent_from_hints", "hinted_but_omitted", "hint_visibility_unknown")
    lines = ["| Experiment | Arm | Called | Missed outside inventory | Missed absent from hints "
             "| Missed despite hint | Missed with unknown hint visibility |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for family, arms in summary["experiments"].items():
        for arm, counts in arms.items():
            cells = [f"{counts[c]:,}" if c in counts else "—" for c in columns]
            lines.append(f"| {family} | `{arm}` | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("planner_dir", type=Path, help="Output folder of src.evaluation.agentic_errors")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--long-context-run", type=Path, default=Path("long_context/results/experiment"))
    parser.add_argument("--dataset-file", type=Path, help="JSONL or saved HF Arrow test data")
    args = parser.parse_args()
    rows = load_rows(args.dataset_file)
    per_task = list(records(rows, args.planner_dir, args.long_context_run))
    summary = summarize(per_task, len(rows))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "summary.json", summary)
    write_json(args.output_dir / "per_task_api_errors.json", per_task)
    (args.output_dir / "counts.md").write_text(table(summary), encoding="utf-8")
    print(table(summary))


if __name__ == "__main__":
    main()
