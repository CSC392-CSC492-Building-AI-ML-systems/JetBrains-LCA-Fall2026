"""Where the agentic arm and the matched one-shot RAG arm miss reference APIs, from saved generations only.

The original script was never committed. This version was written afterwards, from the saved outputs it
has to reproduce (``comparison/error_analysis.json``, ``.md`` and ``per_task_api_errors.json``).

Each reference API counts once per task. It is "called" if the benchmark's parser finds a call with that
name; otherwise it is outside the library inventory, absent from the hints, or present in the hints.
The one-shot arm's hints are the agent's final hint list without the names its planner added.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from .rag_analysis import DATASET

OUTCOMES = ("called", "outside_inventory", "absent_from_hints", "hinted_but_omitted")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_rows(dataset_file=None):
    from datasets import Dataset, load_dataset

    if dataset_file is None:
        return list(load_dataset(DATASET, split="test"))
    if dataset_file.suffix == ".arrow":
        return list(Dataset.from_file(str(dataset_file)))
    return [json.loads(line) for line in dataset_file.read_text(encoding="utf-8").splitlines() if line.strip()]


def called_names(code):
    from ..context.parsed_file import ParsedFile

    return set(ParsedFile(code=code).called_functions)


def classify(reference, called, inventory, hints):
    """Sort each reference API into one outcome; ``hints=None`` means the shown hints are unknown."""
    missed = "hint_visibility_unknown"
    names = ("called", "outside_inventory") + ((missed,) if hints is None else OUTCOMES[2:])
    result = {name: [] for name in names}
    for api in sorted(reference):
        if api in called:
            result["called"].append(api)
        elif api not in inventory:
            result["outside_inventory"].append(api)
        elif hints is None:
            result[missed].append(api)
        else:
            result["hinted_but_omitted" if api in hints else "absent_from_hints"].append(api)
    return result


def analyze(rows, agent_dir, rag_dir):
    tasks, transitions, statuses, planner = [], Counter(), Counter(), Counter()
    totals = {"agentic": Counter(), "matched_rag": Counter()}
    for index, row in enumerate(rows):
        trace = read_json(agent_dir / f"{index}.agent.json")
        statuses[trace["planner"]["status"]] += 1
        final = trace["retrieval"]["selected_apis"]  # the saved list already holds the planner's additions
        added = trace["planner"].get("added_apis", [])
        initial = [api for api in final if api not in added]
        reference, inventory = set(row["unique_apis"]), set(row["project_defined_elements"])
        called = {arm: called_names((directory / f"{index}.py").read_text(encoding="utf-8"))
                  for arm, directory in (("agentic", agent_dir), ("matched_rag", rag_dir))}
        hints = {"agentic": final, "matched_rag": initial}
        task = {"index": index, "repository": row["repo_full_name"], "reference_apis": sorted(reference),
                "initial_hints": initial, "final_hints": final, "added_apis": added}
        state = {}
        for arm in ("agentic", "matched_rag"):
            outcomes = classify(reference, called[arm], inventory, set(hints[arm]))
            task[arm] = {"api_outcomes": outcomes,
                         "planner_added_names_called": sorted(set(added) & called[arm])}
            state[arm] = {api: name for name, apis in outcomes.items() for api in apis}
            totals[arm].update({name: len(apis) for name, apis in outcomes.items()})
        transitions.update((state["matched_rag"][api], state["agentic"][api]) for api in reference)
        found = set(added) & reference
        planner.update({
            "tasks_with_additions": bool(added),
            "tasks_with_reference_additions": bool(found),
            "added_names": len(added),
            "added_names_called_by_agent": len(set(added) & called["agentic"]),
            "reference_additions": len(found),
            "reference_additions_called_by_both": len(found & called["agentic"] & called["matched_rag"]),
            "reference_additions_called_only_by_agent": len(found & called["agentic"] - called["matched_rag"]),
            "reference_additions_called_only_by_rag": len(found & called["matched_rag"] - called["agentic"]),
            "reference_additions_called_by_neither": len(found - called["agentic"] - called["matched_rag"]),
        })
        tasks.append(task)
    report = {
        "tasks": len(tasks),
        "reference_api_occurrences": sum(len(task["reference_apis"]) for task in tasks),
        "api_outcomes": {arm: {name: counts[name] for name in OUTCOMES} for arm, counts in totals.items()},
        "planner": {key: int(value) for key, value in planner.items()},
        "planner_statuses": dict(statuses),
        "transitions": [{"matched_rag": a, "agentic": b, "count": n} for (a, b), n in sorted(transitions.items())],
    }
    return report, tasks


def markdown(report):
    outcomes, planner = report["api_outcomes"], report["planner"]
    labels = (("called", "Called in generated code"), ("outside_inventory", "Missed, outside the library inventory"),
              ("absent_from_hints", "Missed, available but absent from hints"),
              ("hinted_but_omitted", "Missed, present in hints"))
    lines = ["# LBCG agentic error analysis", "",
             f"Matched {report['tasks']} saved test tasks with {report['reference_api_occurrences']} reference API "
             "occurrences. An API counts once per task. Call extraction uses the benchmark’s API recall parser.", "",
             "| Reference API outcome | One-shot BM25 RAG | Agentic |", "|---|---:|---:|"]
    lines += [f"| {label} | {outcomes['matched_rag'][key]} | {outcomes['agentic'][key]} |" for key, label in labels]
    lines += ["", "## Planner additions", "", "| Measure | Count |", "|---|---:|"]
    names = {"tasks_with_additions": "Tasks with additions",
             "tasks_with_reference_additions": "Tasks with reference additions", "added_names": "Added names",
             "added_names_called_by_agent": "Added names called by agent", "reference_additions": "Reference additions",
             "reference_additions_called_by_both": "Reference additions called by both",
             "reference_additions_called_only_by_agent": "Reference additions called only by agent",
             "reference_additions_called_only_by_rag": "Reference additions called only by rag",
             "reference_additions_called_by_neither": "Reference additions called by neither"}
    lines += [f"| {label} | {planner.get(key, 0)} |" for key, label in names.items()]
    lines += ["", "## Paired transitions", "", "| One-shot BM25 RAG | Agentic | Count |", "|---|---|---:|"]
    lines += [f"| {t['matched_rag']} | {t['agentic']} | {t['count']} |" for t in report["transitions"]]
    statuses = ", ".join(f"`{name}` {count}" for name, count in sorted(report["planner_statuses"].items()))
    lines += ["", f"Planner statuses: {statuses}", "",
              "The one-shot hints are reconstructed from the trace’s initial API list by removing the planner’s "
              "appended names. The comparison counts exact API names. Hint visibility and call-name matches are "
              "proxies for available evidence and API usage. These counts do not measure execution correctness or "
              "establish why a generator omitted an API."]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("agent_dir", type=Path)
    parser.add_argument("rag_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dataset-file", type=Path, help="JSONL or saved HF Arrow test data")
    args = parser.parse_args()
    report, tasks = analyze(load_rows(args.dataset_file), args.agent_dir, args.rag_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "error_analysis.json", report)
    write_json(args.output_dir / "per_task_api_errors.json", tasks)
    (args.output_dir / "error_analysis.md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))


if __name__ == "__main__":
    main()
