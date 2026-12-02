git add dashboard/backend/app/sources.py dashboard/backend/tests/test_api.py
git commit -m "Added module summarization results to dashboard source discovery"# Module summarization evaluation

We wanted to see how much the documentation improves when we change the code the model gets to read. We ran four versions on the same 216 Long Code Arena tasks from 43 repositories. For each task, the model received a short description of what to document and the target documentation filename. We used the same GPT-4.1 mini snapshot, final writing instructions, and 2,000-token output limit across the four runs. [Evaluation protocol](RAG_EVALUATION_PROTOCOL.md)

## How the four versions worked

| Version | What we did |
| --- | --- |
| 2K prefix baseline | We gave the model the first 2,000 tokens of the supplied code and asked it to write the documentation in one request. This was our starting point for comparing the other methods. |
| 2K BM25 RAG | We split the supplied code into 400-token chunks with 50 tokens of overlap. BM25 ranked the chunks using the documentation intent and filename stem. We packed the highest-ranked excerpts into a 2,000-token budget and sent them to the model in one request. When the query had no usable terms, we used the prefix. |
| 8K direct context | We reused the prefix workflow and increased the code limit to 8,000 tokens. The model got a longer, continuous stretch of code in the same one-request setup. |
| Agentic code search | We let the model decide what to look for. It could call `search_code` for ranked previews and `read_code` for excerpts from matching chunks. It had up to six calls, with caps of 1,500 code tokens per response and 8,000 returned code tokens in total. It then wrote the documentation from the evidence it collected, using the shared final instructions. |

All four versions used the code supplied with each task. The agent's tools could search that entire code field, including sections beyond the first 8,000 tokens. Reference documentation was available only to the evaluator. [RAG implementation](RAG_IMPLEMENTATION.md) · [Long-context results](../long_context/RESULTS.md) · [Agentic results](../agentic/RESULTS.md)

## How we scored the documentation

We used the paper's CompScore procedure. A Mistral judge saw the code, the generated documentation, and the reference documentation. It compared the two documents in both presentation orders, and we averaged its preference scores. We show the results on the paper's 0–100 scale, where 50 represents an even preference. Our runs used the same pinned judge and the same first 6,000 judge-token limit. We also recorded ROUGE-L as a secondary measure of text overlap. [Long Code Arena paper, Section 2.6](https://arxiv.org/html/2406.11612v1) · [Scoring setup and detailed results](RAG_FOUR_WAY_COMPARISON.md)

## Results against our baseline

| Method | CompScore / 100 | Change vs. 2K prefix | Mean code tokens in final prompt | Generation API cost | Total API request time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2K prefix baseline | 69.83 | — | 1,948 | $0.39 | 26.2 min |
| 2K BM25 RAG | 69.09 | −0.74 | 1,772 | $0.39 | 27.1 min |
| 8K direct context | **72.15** | **+2.32** | 7,203 | $0.71 | 30.1 min |
| Agentic code search | 69.36 | −0.47 | 3,015 | $1.38 | 44.7 min |

Cost covers confirmed generation API charges for all 216 tasks, excluding GPU scoring. Request time sums the recorded API request durations. For the agent, both figures include tool-selection turns and final writing. [Full comparison and uncertainty intervals](RAG_FOUR_WAY_COMPARISON.md)

**8K direct context worked best in our runs.** It gained 2.32 CompScore points over our baseline, with a 95% interval of +0.93 to +4.28 when resampling whole repositories. It also beat the agent by 2.79 points and cost about half as much to generate. The small differences between the 2K prefix, BM25 RAG, and agent were within the uncertainty of our comparison. For a 2K budget, the prefix is the simplest choice our results support. [Paired comparisons](RAG_FOUR_WAY_COMPARISON.md)

BM25 often pulled in code beyond the 2K prefix, but matching the words in the request did not always bring together the code needed for a complete explanation. The agent had a similar problem. It found both supervised MLP classes beyond the 8K prefix in one scikit-learn task, then widened the summary to include a model outside the requested scope. In a statsmodels task, it focused on `PHReg` and missed the `SurvfuncRight` interface that the 8K prefix covered. The agent averaged 4.79 tool calls and returned no code on five tasks. Its ROUGE-L was the highest, while 8K direct context scored highest on the judge's comparison. [RAG error review](RAG_PAIRED_ERROR_REVIEW.md) · [Four-way examples](RAG_FOUR_WAY_COMPARISON.md)

## How this compares to the paper

The paper's Table 22 reports CompScore for several models at different code budgets. Its GPT-3.5 result went from 36.83 at 128 tokens to 49.48 at 2K. GPT-4 went from 45.62 to 57.33 over the same range, and its 2K result was the highest in that table. We saw the same general pattern within our prefix runs, with GPT-4.1 mini going from 69.83 at 2K to 72.15 at 8K. Our scores are numerically higher, but the generator changed between the paper and our runs. The comparison we can make with the generator held fixed is the 2.32-point gain from 2K to 8K in our own experiment. [Long Code Arena paper, Appendix F, Table 22](https://arxiv.org/html/2406.11612v1) · [Four-way comparison](RAG_FOUR_WAY_COMPARISON.md)

## What we would use

We would use **8K direct context** for this benchmark. It gave us the best CompScore in a single request per task. The agent and direct-context runs shared an 8K allowance, but the agent returned an average of 4,333 code tokens through its tools and used fewer in the final prompt after assembling the evidence. So this compares the workflows as we actually ran them, including differences in evidence selection, amount read, and number of requests. When we left out the 12 tasks used for agent development, 8K direct context still led the agent by 2.85 points across the other 204 tasks. One limit of the evaluation is that the judge sees only the first 6,000 tokens under its tokenizer, so it can miss evidence a method found later in the code. [Sensitivity check and scoring details](RAG_FOUR_WAY_COMPARISON.md)
