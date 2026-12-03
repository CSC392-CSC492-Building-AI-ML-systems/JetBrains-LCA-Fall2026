import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from datasets import load_dataset
from openai import APITimeoutError
from tqdm import tqdm

from ..metrics.chrf import ChrF
from ..metrics.metric import Metric
from ..metrics.overlap import Overlap
from ..models.example_generation_model import ExampleGenerationModel
from ..models.openai_model import OpenAIModel
from ..models.together_model import TogetherModel
from .rag_analysis import prediction_directory

def extract_code(message):
    if "```python" in message:
        return message.split("```python")[1].split("```")[0].strip()
    if "```" in message:
        return message.split("```")[1].split("```")[0].strip()
    if "<code>" in message:
        return message.split("<code>")[1].split("</code>")[0].strip()
    return message.strip()



def evaluate(model: ExampleGenerationModel, metrics: list[Metric], data_path: str, limit: int | None = None,
             *, save_per_example: bool = False, cached_only: bool = False, run_dir: Path | None = None):
    print(f"Evaluating model {model.name()}")

    dataset = load_dataset("JetBrains-Research/lca-library-based-code-generation", split="test")
    if limit:
        dataset = dataset.select(range(limit))
    n_samples = len(dataset)

    evaluation_result_path = run_dir if run_dir is not None else os.path.join(data_path, model.name())
    metadata_name = "metadata.json" if not limit else f"metadata_limit{limit}.json"
    metadata_path = os.path.join(evaluation_result_path, metadata_name)

    os.makedirs(evaluation_result_path, exist_ok=True)

    scores = defaultdict(list)

    for i, sample in tqdm(enumerate(dataset)):
        generated_file = os.path.join(evaluation_result_path, f"{i}.py")
        generated_example = ""
        if os.path.exists(generated_file):
            with open(generated_file, "r", encoding="utf-8") as fin:
                generated_example = fin.read()
        if not generated_example.strip():
            if cached_only:
                raise ValueError(f"Missing saved generation for sample {i} in {evaluation_result_path}")
            try:
                generated_example = model.generate(sample["instruction"], sample["project_defined_elements"])
            except APITimeoutError as error:
                raise RuntimeError(
                    f"Model request timed out for sample {i} after retries. "
                    "Rerun the same command to resume from saved generations."
                ) from error
            if not isinstance(generated_example, str) or not generated_example.strip():
                raise RuntimeError(f"{model.name()} returned no generated text for sample {i}")
            if hasattr(model, "last_agent"):
                trace_path = os.path.join(evaluation_result_path, f"{i}.agent.json")
                with open(trace_path, "w", encoding="utf-8") as fout:
                    json.dump({"planner": model.last_agent, "retrieval": model.last_retrieval}, fout, indent=2)
            with open(generated_file, "w", encoding="utf-8") as fout:
                fout.write(generated_example)

        generated_example = extract_code(generated_example)
        for metric in metrics:
            score = metric.score(generated_example, sample["clean_reference"], sample["unique_apis"])
            scores[metric.name()].append(score)

    for metric in metrics:
        print(f"Average score for {metric.name()}: {np.mean(scores[metric.name()]):.3f}")
    print()

    metadata = {
    "metrics": {m.name(): {"mean": float(np.mean(scores[m.name()]))} for m in metrics},
    "name": model.name(),
    "split": "test",
    "n_samples": n_samples,
    "limit": limit,
    **(model.config() if hasattr(model, "config") else {}),
    }
    with open(metadata_path, "w") as fout:
        json.dump(metadata, fout)
    if save_per_example:
        tag = "" if limit is None else f"_limit{limit}"
        rows = [
            {"index": i, **{name: float(values[i]) for name, values in scores.items()}}
            for i in range(n_samples)
        ]
        with open(os.path.join(evaluation_result_path, f"per_example_metrics{tag}.json"), "w", encoding="utf-8") as fout:
            json.dump(rows, fout, indent=2)
    return metadata


def evaluate_openai(model_name, use_bm25=False):
    model = OpenAIModel(model_name, use_bm25)
    evaluate(model, [ChrF(), Overlap()], ".", run_dir=prediction_directory(Path("."), model.name()))


def evaluate_together(model_name, use_bm25=False):
    model = TogetherModel(model_name, use_bm25)
    evaluate(model, [ChrF(), Overlap()], ".", run_dir=prediction_directory(Path("."), model.name()))


if __name__ == "__main__":
    for use_bm25 in (False, True):
        for model_name in ("gpt-3.5-turbo-0125", "gpt-4-0125-preview"):
            evaluate_openai(model_name, use_bm25)
        for model_name in (
            "codellama/CodeLlama-7b-Instruct-hf",
            "codellama/CodeLlama-70b-Instruct-hf",
            "mistralai/Mistral-7B-Instruct-v0.3",
            "mistralai/Mixtral-8x7B-Instruct-v0.1",
        ):
            evaluate_together(model_name, use_bm25)
