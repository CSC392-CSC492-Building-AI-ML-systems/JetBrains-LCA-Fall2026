# 🏟️ Long Code Arena Baselines

## CSC398 team project (Fall 2026): retrieval and agents on Long Code Arena

This repository is the JetBrains Long Code Arena baselines plus our team's work: we added retrieval-augmented context (RAG) and,
for some tasks, an agent to the baselines, then measured the change on the benchmarks' own test data under the paper's protocol.
Each task folder is one team member's work; start with the task's own README.

| task folder | what we added | how to check it | main contributor (from the git history) |
|---|---|---|---|
| [`project_level_code_completion/`](project_level_code_completion/README.md) | BM25 retrieval over code chunks (RAG), a planner agent that edits the retrieved context, a failure taxonomy | 288 CPU-only unit tests, and every table and figure rebuilt from stored results without a GPU ([steps](project_level_code_completion/README.md#tests-and-reproducing-the-results)). Retrieval reaches 0.525 exact match on `medium_context` with CodeLlama-7B; the agent reaches 0.513 ([final table](project_level_code_completion/experiments/reports/final/final_experiment_table.md)) | Adriana |
| [`bug_localization/`](bug_localization/README.md) | BM25 retrieval, a long-context study and an agent loop | 115 offline unit tests, no API key needed ([setup](bug_localization/README.md#-setup-tests--dataset)). The README holds the results table: RAG with a 65k budget ranks best (MAP 0.6510) | Talha |
| [`ci-builds-repair/`](ci-builds-repair/README.md) | long-context, lean-RAG and agentic experiments for CI build repair | stored results and the four-approach comparison are in [`RESULTS.md`](ci-builds-repair/RESULTS.md); new inference runs need Apple Silicon (MLX), and the metrics are offline patch and syntax checks, not full CI Pass@1 | Faizaan |
| [`module_summarization/`](module_summarization/README.md) | RAG and an agent for module summarization | [RAG guide](module_summarization/docs/RAG_IMPLEMENTATION.md), [evaluation protocol](module_summarization/docs/RAG_EVALUATION_PROTOCOL.md); generation and metrics need an OpenAI or Together.AI key | Haifa |
| [`dashboard/`](dashboard/README.md) | a dashboard that launches and shows runs | quick start in its README | Haifa |

`library_based_code_generation/` is not covered by this section; see its own [README](library_based_code_generation/README.md).

What a full re-run needs: the project-level code completion runs need a GPU (CodeLlama-7B) and the agent runs call a language model
(local, rented or hosted), and the other tasks need the API keys or hardware named in their READMEs. Everything that can be checked on
a laptop is in the "how to check it" column.

## What is Long Code Arena? 

[**Long Code Arena**](https://huggingface.co/spaces/JetBrains-Research/long-code-arena) is a suite of benchmarks for code-related tasks with large contexts, up to a whole code repository.
It currently spans six different tasks and contains six datasets:
* 🤗 [Library-based code generation](https://huggingface.co/datasets/JetBrains-Research/lca-library-based-code-generation)
* 🤗 [CI builds repair](https://huggingface.co/datasets/JetBrains-Research/lca-ci-builds-repair)
* 🤗 [Project-level code completion](https://huggingface.co/datasets/JetBrains-Research/lca-project-level-code-completion)
* 🤗 [Commit message generation](https://huggingface.co/datasets/JetBrains-Research/lca-commit-message-generation)
* 🤗 [Bug localization](https://huggingface.co/datasets/JetBrains-Research/lca-bug-localization)
* 🤗 [Module summarization](https://huggingface.co/datasets/JetBrains-Research/lca-module-summarization)

## Where are the baselines? 

For each task, we have different approaches and environments. You can find the baseline solutions and the necessary information about each task in the corresponding directories. 

## How can I submit my results? 

We are excited to invite you to participate in solving our [benchmarks]((https://huggingface.co/spaces/JetBrains-Research/long-code-arena))! To submit your results, please send the following materials to our 📩 email (lca@jetbrains.com):  
* **Results**: Include the summary of your benchmark outcomes.
* **Reproduction Package**: To ensure the integrity and reproducibility of your results, please include the code for context collection (if any), generation of predictions, and evaluating. You can follow [our baselines](https://github.com/JetBrains-Research/lca-baselines) as a reference.  
* **Metadata**: Model information, organization name, licence of your model, context size, and other information you find relevant.
