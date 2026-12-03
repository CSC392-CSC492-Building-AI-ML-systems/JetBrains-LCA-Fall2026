# Agent development artifacts

The [initial config](initial/config.json) selected tasks 13, 91, 102, 160, and 212. Task 13 completed with the original runner. On task 91, the model started drafting during a search turn and hit its output limit. The recovery reused four saved turns and made the final writing request after the runner fix. The recovered output records the fix's source hash. Tasks 102, 160, and 212 ran with the revised runner under the [remainder config](remainder/config.json).

These artifacts record development behavior. The [full run scores](../results/agentic-8k-full-fbc31a6c0d568440/compscore_results.json) cover all 216 tasks. The [sensitivity analysis](../../docs/RAG_FOUR_WAY_COMPARISON.md#sensitivity-to-development-tasks) also compares the methods after excluding all 12 tasks reviewed during agent development. For setup and run commands, see the [agentic README](../README.md#run-and-resume).
