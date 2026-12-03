# Agentic API retrieval

The planner starts with the same BM25 hints as the one-shot control. It can search the library API inventory and append API names before the generator writes code.

- [Full matched comparison](results/agentic/together/Qwen--Qwen3.5-9B_s3_k10/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B/comparison/comparison.md)
- [Planner error analysis](results/agentic/together/Qwen--Qwen3.5-9B_s3_k10/rag_v2_bm25-normalized_k20_b8000/Qwen/Qwen3.5-9B/comparison/error_analysis.md)
- [Matched RAG control outputs](results/matched-rag/)

From `library_based_code_generation/`, run either arm with `TOGETHER_API_KEY` set:

```bash
python -m src.evaluation.agentic --provider together --model "Qwen/Qwen3.5-9B"
python -m src.evaluation.agentic --provider together --model "Qwen/Qwen3.5-9B" --arm matched-rag
```

The CLI reuses saved generations and writes under `agentic/results/`. When both runs are available, the control command writes the paired comparison in the agentic run's `comparison/` directory.
