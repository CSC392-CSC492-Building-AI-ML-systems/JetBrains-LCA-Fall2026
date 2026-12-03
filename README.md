# 🏟️ Long Code Arena Baselines

## CSC398 team project (Fall 2026): retrieval and agents on Long Code Arena

This repository is the JetBrains Long Code Arena baselines plus our team's work. For five tasks we added ways of choosing the
model's context (retrieval, long context, agents) and measured each change against a baseline on the benchmark's data; for commit
message generation we replicated the baseline; a dashboard shows saved results. Each task folder has its own README and setup.

### Tasks and results

| task folder | what we did | main result | main contributor (git history) |
|---|---|---|---|
| [`project_level_code_completion/`](project_level_code_completion/README.md) | BM25 retrieval over code chunks (RAG), a planner agent that edits the retrieved context, failure taxonomy | Exact match on `medium_context` (CodeLlama-7B): RAG 0.525, agent 0.513 ([final table](project_level_code_completion/experiments/reports/final/final_experiment_table.md)) | Adriana |
| [`library_based_code_generation/`](library_based_code_generation/README.md) | dense and hybrid retrieval, API-list budgets, a search agent, error analysis | GPT-4.1: BM25-selected 8K list has the highest API recall (0.470 vs 0.440 for direct 8K); the agent shows no clear gain over one-shot RAG | Harleen |
| [`module_summarization/`](module_summarization/README.md) | BM25 retrieval, 8K direct context, agentic code search | CompScore on 216 tasks: 8K direct context 72.15, 2K prefix 69.83, agent 69.36, BM25 69.09 | Haifa |
| [`bug_localization/`](bug_localization/README.md) | BM25 retrieval, long-context study, agent loop | MAP on 50 issues: RAG with a 65k budget 0.6510, issue-only 0.6049, agent 0.6158 | Talha |
| [`ci-builds-repair/`](ci-builds-repair/README.md) | lean RAG, long context and an agent for CI repair | Local CI Pass@1 on 7 runnable workflows, 3 seeds: lean RAG 6/21, standard and agent 4/21, long context 0/21 | Faizaan |
| [`commit_message_generation/`](commit_message_generation/README.md) | replication of the CodeT5 baseline (3 seeds, 163 commits) | BLEU 0.360 (paper 0.355) ([results](commit_message_generation/RESULTS.md)) | Garima |
| [`dashboard/`](dashboard/README.md) | web dashboard over the saved results | reads library, CI repair and module summarization results | Haifa |

### How to test it without a GPU or API key

Clone first. On Windows add `-c core.longpaths=true`, because some saved result files have long paths and a plain clone can fail
with "Filename too long":

```bash
git clone -c core.longpaths=true https://github.com/CSC392-CSC492-Building-AI-ML-systems/JetBrains-LCA-Fall2026.git
```

Then follow the linked setup section; each uses its own virtual environment and Python 3.11.

| folder | what you can run | setup |
|---|---|---|
| project-level code completion | 288 unit tests; rebuild every report table and figure from stored per-line results | [steps](project_level_code_completion/README.md#tests-and-reproducing-the-results) |
| library-based generation | 24 unit tests; re-score the saved predictions and verify the archived run (downloads the test dataset) | [setup](library_based_code_generation/README.md#setup) |
| module summarization | 30 unit tests; saved predictions and scores are in the folder (Linux or macOS) | [setup](module_summarization/README.md#setup) |
| bug localization | 115 unit tests and an offline end-to-end smoke run | [setup](bug_localization/README.md#-setup-tests--dataset) |
| CI builds repair | 88 unit tests (3 skipped) | [setup](ci-builds-repair/README.md#check-it-on-any-machine-no-model-no-api-key) |
| commit message generation | re-score the committed predictions on CPU (downloads a scoring model) | [replication](commit_message_generation/README.md#our-replication) |
| dashboard | 8 backend tests; start the app and browse the saved runs (needs Node 18+) | [quick start](dashboard/README.md#quick-start) |

New model runs need more: a GPU for project-level code completion, commit message generation (or a CPU, slower) and the judge
scoring in module summarization; Apple Silicon for CI repair; and API keys for the hosted models. Each task README says which.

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
