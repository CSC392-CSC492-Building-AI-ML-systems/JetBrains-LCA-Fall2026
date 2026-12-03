# Module summarization with agentic code search

## Final results

Agentic code search completed all **216 tasks** and scored **69.36 CompScore / 100**. It was 0.47 points below the 2K prefix baseline (95% repository-bootstrap interval −2.15 to +1.24) and 2.79 points below 8K direct context. Generation cost $1.38 and summed API request time was 44.7 minutes, including tool selection and final writing. The agent averaged 4.79 tool calls per task, returned no code on five tasks, and hit the final output cap on one task. [Per-task scores](results/agentic-8k-full-fbc31a6c0d568440/compscore_results.json) · [Four-way comparison](../docs/RAG_FOUR_WAY_COMPARISON.md) · [Failure report](../docs/MODULE_SUMMARIZATION_FAILURE_REPORT.md)

This arm uses the same 216 tasks, GPT‑4.1 mini snapshot, supplied source, documentation prompt, output cap, and judge specified in the [evaluation protocol](../docs/RAG_EVALUATION_PROTOCOL.md). It starts with the intent and filename, then chooses which parts of the supplied code to inspect. Reference documentation is read by the evaluator.

## Search and final writing

- `search_code(query)` returns up to three ranked BM25 previews and task-local chunk IDs. `read_code(chunk_id)` reads from a previously returned hit and can extend into the following code. Every excerpt records its character offsets in the supplied source.
- The loop permits six search turns with at most one tool call per turn. Each response can return up to 1,500 GPT‑2 code tokens, with an 8,000-token aggregate cap. Previews and overlapping code returned on different calls count toward the cap. Repeated calls, invalid arguments, and no matches are recorded and consume a turn.
- On early completion or a limit, including a capped search draft, a separate final request uses the original baseline system message and documentation prompt with the observed source excerpts, in source order with overlaps removed. The final request has a 2,000-token output cap. The stored context includes only text actually returned by the tools.
- A task can use up to seven API requests, or 1,512 across the full set. Tool schemas, tool outputs, and accumulated search history are included in per-request spending reservations. Report provider tokens and cost across all turns, including code the API receives again in history.

## Run and resume

Start with the [shared setup](../README.md#setup) and run from `module_summarization/`. Use the archived Arrow dataset and pinned GPT‑2 tokenizer. Set `RAG_DATA`, `RAG_TOKENIZER`, `RAG_ENV_FILE`, and `RAG_LEDGER` to their local paths. Use the same ledger as the previous experiments and a persistent `RAG_WORK_DIR` outside the checkout.

```sh
python -m unittest discover -s agentic/tests -v

python -m agentic.run --config "$RAG_CONFIG" \
  --dataset "$RAG_DATA" --tokenizer "$RAG_TOKENIZER" \
  --env-file "$RAG_ENV_FILE" --ledger "$RAG_LEDGER" \
  --output-root "$RAG_WORK_DIR" --cache-dir "$RAG_WORK_DIR/index_cache"
```

Use `RAG_CONFIG=agentic/smoke/config.json` and add `--force-tool-limit-id 4` to the command for the five-task smoke run. Use the [development configs](development/) for the follow-up cases. The archived smoke and development outputs record retrieval behavior and measured usage. Use actual provider usage to estimate the full cost against the remaining ledger balance before setting `RAG_CONFIG=agentic/full.json`.

Each successful API response is checkpointed before its charge settles. Tool responses are saved turn by turn and checked during replay. Run the same command with the same working directory and ledger to replay completed turns or resume verified tasks. Requests without a persisted response retain their reservation when billing is uncertain and require reconciliation. Failed requests stop the run and are logged. Automatic retries are disabled. A nonempty final response cut off at the output cap retains its length finish reason for review. Final outputs use the shared manifest, prediction, and context formats. The per-task generation JSON includes tool arguments, returned excerpts, stop reason, per-turn usage, cost, latency, and retry count.

Offline validation searched task 159, whose supplied code contains 23,189,964 characters. It located and verified a code excerpt starting at offset 23,188,083. A mocked smoke run also verified six tool calls, a seventh final request, and replay without new requests.

## Evaluate and compare

Use [the long-context scoring commands](../long_context/README.md#analyze-and-score) with the agent run directory. The same CompScore judge and 6K judge context apply. The [saved agent run](results/agentic-8k-full-fbc31a6c0d568440/) contains the predictions, tool evidence, and scores used by the dashboard. Rescoring the agent arm takes 432 judge evaluations, two per prediction.

The primary comparison evaluates the complete agent workflow against 8K direct context under the same maximum code allowance. The comparison also reports a sensitivity check on the 204 tasks outside the 12 used for agent development. [Development artifacts](development/README.md) · [Sensitivity analysis](../docs/RAG_FOUR_WAY_COMPARISON.md#sensitivity-to-development-tasks)
