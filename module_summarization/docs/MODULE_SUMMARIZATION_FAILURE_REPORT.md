# Module summarization failure report

All four approaches generated and received scores for the same 216 Long Code Arena tasks across 43 repositories. The 8K direct-context approach had the highest mean CompScore. Summaries lost coverage or accuracy when relevant code fell outside the visible excerpt, search returned incomplete or off-topic evidence, or the summary misused the evidence it received. The 12-case paired review was selected after scoring, and the 8K and agentic examples come from selected saved outputs. These examples cannot estimate how often each failure occurred across the benchmark. See the repository sources below and the [evaluation summary](MODULE_SUMMARIZATION_EVALUATION.md).

## Failures by approach

| Approach | Observed failure | What the evidence shows |
| --- | --- | --- |
| **2K prefix** | On WESTPA `w_trace` (task 37), the summary documented the internal `Trace` class and omitted the requested command-line interface. | The first 2,000 code tokens missed the argument parser and usage text. BM25 retrieved both and explained the command syntax. |
| **2K BM25 RAG** | On NumPy compatibility (task 160), the summary generalized a `Generator` note and missed distinctions in the reproducibility policy. | The retrieved note covered only part of the policy. In OpenPype LDAP synchronization (task 4), the retrieved code explicitly pointed to `session.call`, yet the summary still recommended the deprecated `session.delayed_job`. |
| **8K direct context** | On OpenPype LDAP synchronization (task 4), the summary omitted the LDAP job API. On scikit-learn supervised neural networks (task 199), the prefix missed the main MLP estimator definitions. | The larger prefix still excluded relevant code in these tasks. Agentic search found `MLPClassifier` and `MLPRegressor` beyond the prefix in task 199. |
| **Agentic code search** | On statsmodels survival analysis (task 49), the agent discussed `PHReg` and omitted `SurvfuncRight`, which the 8K prefix covered. On the LDAP task, it retrieved guidance to use `session.call` and still recommended the deprecated method. | Search could retrieve a related interface while missing the requested one. Correct evidence could also reach the writer without yielding correct guidance. The agent returned no code on five tasks, and one final summary reached the output cap. These cases were included in the evaluation. |

## Performance, cost, and request time

| Approach | Mean CompScore / 100 | Change vs. 2K prefix | Generation API cost (USD) | Total API request time |
| --- | ---: | ---: | ---: | ---: |
| 2K prefix | 69.83 | — | $0.39 | 26.2 min |
| 2K BM25 RAG | 69.09 | −0.74 | $0.39 | 27.1 min |
| 8K direct context | **72.15** | **+2.32** | $0.71 | 30.1 min |
| Agentic code search | 69.36 | −0.47 | $1.38 | 44.7 min |

The 8K direct-context gain over the baseline had a 95% repository-bootstrap interval of +0.93 to +4.28 points. The intervals for BM25 and agentic search versus the baseline both crossed zero. Agentic search had the highest confirmed generation cost and summed request time. Cost covers confirmed generation API charges and excludes GPU judging. Request time sums recorded API request durations across the run. Agentic totals include tool-selection requests and final writing.

## Evaluation limitations

- **The supplied code can omit reference details.** In the SQLAlchemy ORM events task, the reference discusses `do_orm_execute` and `before_flush`. Neither hook name appears in the available code. All four approaches used the same task-provided code pool.
- **CompScore can miss coverage problems.** On a statsmodels overview, both 2K variants focused on zero-inflated models and omitted other requested families while scoring near the top of the scale. The judge also received only the first 6,000 code tokens under its tokenizer, so it could miss evidence later in the source.
- **The 8K and agentic comparison reflects the workflows as run.** Direct context put about 7,203 code tokens in the final prompt on average. The agent retrieved about 4,333 code tokens and used about 3,015 in its final prompt. The experiment does not isolate the effects of evidence selection, the amount of code shown, and the extra requests.

## Repository sources

[Four-way comparison](RAG_FOUR_WAY_COMPARISON.md) covers the metrics and the 8K and agentic examples. [Paired error review](RAG_PAIRED_ERROR_REVIEW.md) covers the 2K cases. [Evaluation protocol](RAG_EVALUATION_PROTOCOL.md) describes the scoring setup.
