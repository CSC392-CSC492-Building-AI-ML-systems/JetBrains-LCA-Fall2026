"""Unpaid audit of API-name coverage and official BM25 top-20 retrieval."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from collections import Counter
from importlib.metadata import version

from src.context.long_context import HINT, PROMPT
from src.models.utils import split_identifier


def coverage(available, reference):
    gold = set(reference)
    return len(set(available) & gold) / len(gold) if gold else None


def repository_identity_consistent(row):
    full = row.get("repo_full_name", "").casefold()
    owner, name = row.get("repo_owner", "").casefold(), row.get("repo_name", "").casefold()
    return bool(owner and name and full in (f"{owner}/{name}", f"{owner}__{name}"))


def summarize(records):
    def avg(key):
        values = [r[key] for r in records if r[key] is not None]
        return mean(values) if values else None
    lengths = sorted(r["full_context_tokens"] for r in records)
    return {"tasks": len(records), "nonempty_reference_tasks": sum(r["full_list_recall"] is not None for r in records),
            "full_list_reference_recall_macro": avg("full_list_recall"),
            "official_bm25_at20_reference_recall_macro": avg("bm25_at20_recall"),
            "macro_retrieval_gap": avg("retrieval_gap"),
            "tasks_with_gold_beyond_top20": sum(r["retrieval_gap"] > 0 for r in records if r["retrieval_gap"] is not None),
            "full_context_tokens": {"min": min(lengths), "median": lengths[len(lengths)//2],
                                    "p90": lengths[int(.9*(len(lengths)-1))], "max": max(lengths), "mean": mean(lengths)},
            "tasks_full_context_fits_8192": sum(t <= 8192 for t in lengths),
            "tasks_full_context_fits_65536": sum(t <= 65536 for t in lengths)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-file", type=Path, help="Local test JSONL or Arrow file")
    parser.add_argument("--revision")
    parser.add_argument("--output-dir", type=Path, default=Path("long_context/audit"))
    args = parser.parse_args()
    import numpy as np
    from rank_bm25 import BM25Okapi
    import tiktoken
    from datasets import Dataset, load_dataset
    if args.dataset_file:
        rows = (list(Dataset.from_file(str(args.dataset_file))) if args.dataset_file.suffix == ".arrow" else
                [json.loads(s) for s in args.dataset_file.read_text(encoding="utf-8").splitlines() if s.strip()])
        revision = None
    else:
        from huggingface_hub import HfApi
        revision = args.revision or HfApi().dataset_info("JetBrains-Research/lca-library-based-code-generation").sha
        rows = list(load_dataset("JetBrains-Research/lca-library-based-code-generation", split="test", revision=revision))
    if not rows:
        raise ValueError("No dataset rows")
    encoding = tiktoken.get_encoding("o200k_base")
    count = lambda s: len(encoding.encode(s, disallowed_special=()))
    records = []
    for index, row in enumerate(rows):
        apis, gold = row["project_defined_elements"], row["unique_apis"]
        corpus = [split_identifier(a) for a in apis]
        if corpus and any(corpus):
            bm25 = BM25Okapi(corpus)
            query = "".join(c for c in row["instruction"] if c.isalnum() or c == " ").lower().split(" ")
            # Deliberately reproduce the official baseline's reverse-argsort ties.
            ranked = [apis[i] for i in reversed(np.argsort(bm25.get_scores(query)))]
        else:
            ranked = list(reversed(apis))
        full, top20 = coverage(apis, gold), coverage(ranked[:20], gold)
        context = HINT + ", ".join(apis) if apis else ""
        records.append({"index": index, "candidate_names": len(apis), "distinct_candidate_names": len(set(apis)),
                        "repo_full_name": row.get("repo_full_name"),
                        "reference_names": len(set(gold)), "full_list_recall": full, "bm25_at20_recall": top20,
                        "retrieval_gap": full - top20 if full is not None else None,
                        "full_context_tokens": count(context),
                        "full_prompt_tokens_estimate": count(PROMPT + row["instruction"] + context) + 32,
                        "plain_prompt_tokens_estimate": count(PROMPT + row["instruction"]) + 32,
                        "top20_prompt_tokens_estimate": count(PROMPT + row["instruction"] + (HINT + ", ".join(ranked[:20]) if ranked else "")) + 32,
                        "reference_names_absent_from_corpus": sorted(set(gold) - set(apis)),
                        "reference_names_missed_at20": sorted((set(gold) & set(apis)) - set(ranked[:20]))})
    group_candidates = {}
    for field in rows[0]:
        if any(term in field.lower() for term in ("repo", "library", "project")) and field != "project_defined_elements":
            values = [r.get(field) for r in rows]
            if all(isinstance(v, str) and v for v in values):
                group_candidates[field] = {"unique_values": len(set(values)), "requires_manual_identity_verification": True}
    summary = {**summarize(records), "dataset_revision": revision,
               "packages": {p: version(p) for p in ("datasets", "numpy", "rank-bm25", "tiktoken")},
               "repository_identity_consistent": all(repository_identity_consistent(r) for r in rows),
               "repository_group_sizes": dict(Counter(r.get("repo_full_name") for r in rows)),
               "dataset_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
               "tokenizer": "o200k_base", "group_field_candidates": group_candidates,
               "dataset_columns": list(rows[0]), "generation_calls": 0,
               "interpretation": "Full-list recall is a hint-coverage ceiling, not a generation-recall ceiling: models can use unlisted APIs."}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("summary.json", summary), ("per_task.json", records)):
        (args.output_dir/name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
