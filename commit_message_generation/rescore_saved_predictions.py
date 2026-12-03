"""Re-score the committed predictions on CPU and compare with the committed averages (no generation).

``baseline_replication.py --evaluate-only`` needs the run folders of the original machine. This script
needs only ``replication_results/``: it splits ``predictions.jsonl`` by seed, scores each run with the same
metric function and random seed as the runner, and compares the three-run means with ``aggregate.json``.

Usage (from commit_message_generation/): python rescore_saved_predictions.py
"""

import json
import sys
import tempfile
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SAVED = ROOT / "replication_results"
TOLERANCE = 1e-3


def main():
    from transformers import set_seed

    from run_baseline import compute_metrics

    saved = json.loads((SAVED / "aggregate.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (SAVED / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]
    runs = []
    with tempfile.TemporaryDirectory() as folder:
        for seed in saved["seeds"]:
            chosen = [{k: v for k, v in row.items() if k != "seed"} for row in rows if row["seed"] == seed]
            if len(chosen) != saved["num_examples_per_seed"]:
                raise ValueError(f"Seed {seed} has {len(chosen)} predictions")
            path = Path(folder) / f"seed_{seed}.jsonl"
            path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen), encoding="utf-8")
            set_seed(seed)  # ROUGE uses bootstrap sampling
            runs.append({key: float(value) for key, value in compute_metrics(str(path)).items()})
    different = []
    print(f"{'metric':22s} {'saved':>12s} {'rescored':>12s}")
    for key, expected in saved["mean"].items():
        value = mean(run[key] for run in runs)
        print(f"{key:22s} {expected:12.6f} {value:12.6f}")
        if abs(value - expected) > TOLERANCE:
            different.append(key)
    print("PASSED" if not different else f"DIFFERENT: {', '.join(different)}")
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
