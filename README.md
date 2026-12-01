# 🏟️ Long Code Arena Baselines

## CSC398 team project (Fall 2026): retrieval and agents on Long Code Arena

This repository is the JetBrains Long Code Arena baselines plus our team's work: we added retrieval-augmented context (RAG) and,
for some tasks, an agent to the baselines, then measured the change on the benchmarks' own test data under the paper's protocol.
Each task folder is one team member's work; start with the task's own README.

| task folder | what we added | main contributor (from the git history) |
|---|---|---|
| [`project_level_code_completion/`](project_level_code_completion/README.md) | BM25 retrieval over code chunks, a planner agent that edits the retrieved context, all experiments, a failure taxonomy | Adriana |
| [`ci-builds-repair/`](ci-builds-repair/README.md) | long-context and agentic experiments for CI build repair | Faizaan |
| [`library_based_code_generation/`](library_based_code_generation/) | RAG and long-context evaluation | Harleen (no longer in the group) |
| [`module_summarization/`](module_summarization/) | module summarization experiments | Haifa |
| [`bug_localization/`](bug_localization/) | retrieval and agent code for bug localization, results and comparison | Talha |
| [`dashboard/`](dashboard/) | dashboard for launching and viewing runs | Haifa |

To try the project-level code completion work (the largest part), follow the "Start here" table in
[`project_level_code_completion/README.md`](project_level_code_completion/README.md): install with `poetry install`, clone the
tree-sitter grammar, run the 288 CPU-only unit tests with `bash experiments/scripts/tools/run_tests.sh with-grammar`, and rebuild every
table and figure of the report from the stored results without a GPU (commands in
[`experiments/scripts/README.md`](project_level_code_completion/experiments/scripts/README.md)). Full runs need a GPU.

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
