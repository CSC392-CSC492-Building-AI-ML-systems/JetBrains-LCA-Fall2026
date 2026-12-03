"""Run the agentic API retrieval arm with the standard LBCG evaluator."""

import argparse
from pathlib import Path

from ..metrics.chrf import ChrF
from ..metrics.overlap import Overlap
from ..models.agentic_model import AgenticModel, TogetherAgenticModel, TogetherMatchedRAGModel, agentic_run_name
from ..models.rag_model import RAGModel
from .agentic_report import build_report
from .evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--provider", choices=("openai", "together"), default="openai")
    parser.add_argument("--planner-model")
    parser.add_argument("--max-searches", type=int, default=3)
    parser.add_argument("--search-k", type=int, default=10)
    parser.add_argument("--k", type=int, default=20)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output-dir", default="agentic/results")
    parser.add_argument("--arm", choices=("agentic", "matched-rag"), default="agentic")
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if args.arm == "matched-rag":
        model_class = RAGModel if args.provider == "openai" else TogetherMatchedRAGModel
        model = model_class(args.model, k=args.k)
        output_dir /= Path("matched-rag") / args.provider
    else:
        model_class = AgenticModel if args.provider == "openai" else TogetherAgenticModel
        model = model_class(
            args.model, planner_model=args.planner_model, k=args.k,
            max_searches=args.max_searches, search_k=args.search_k,
        )
    evaluate(model, [ChrF(), Overlap()], str(output_dir), limit=args.limit, save_per_example=True)
    if args.arm == "matched-rag":
        root = Path(args.output_dir)
        agent_dir = root / agentic_run_name(
            args.provider, args.planner_model or args.model, args.max_searches, args.search_k, model.name(),
        )
        tag = "" if args.limit is None else f"_limit{args.limit}"
        if (agent_dir / f"metadata{tag}.json").is_file():
            build_report(agent_dir, output_dir / model.name(), agent_dir / f"comparison{tag}",
                         args.limit, rescore_cached=True)


if __name__ == "__main__":
    main()
