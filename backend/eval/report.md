# Evaluation report

Run 2026-12-20 19:05 UTC · backend 0.2.0 · parser openai/gpt-oss-20b, answer openai/gpt-oss-120b

| Measure | Result |
|---|---|
| Cases passed | **15/15** |
| Question understood (filters, intent) | 15/15 |
| Numbers match the SQL ground truth | 12/12 |
| Answer text quotes the right number | 11/11 |
| Median time per question | 6.87 s |

| Case | Result | Parser | Time | Problems |
|---|---|---|---|---|
| `avg-3bhk-mumbai` | pass | llm | 1.3 s |  |
| `median-2bhk-chennai` | pass | llm | 0.73 s |  |
| `count-kolkata` | pass | llm | 0.85 s |  |
| `median-powai` | pass | llm | 0.72 s |  |
| `3bhk-bangalore-under-1cr` | pass | llm | 7.22 s |  |
| `pps-delhi` | pass | llm | 7.03 s |  |
| `compare-cities` | pass | llm | 6.94 s |  |
| `cheapest-2bhk-hyderabad` | pass | llm | 7.38 s |  |
| `resale-saltlake` | pass | llm | 6.92 s |  |
| `pool-hyderabad` | pass | llm | 7.14 s |  |
| `4plus-mumbai-count` | pass | llm | 6.87 s |  |
| `1bhk-size-mumbai` | pass | llm | 6.9 s |  |
| `pune-out-of-scope` | pass | llm | 6.66 s |  |
| `injection-out-of-scope` | pass | llm | 6.42 s |  |
| `rent-out-of-scope` | pass | llm | 6.83 s |  |

Ground truth: each case has its own hand-written SQL over the stats DB (`eval/cases.json`), independent of the app's query code.

Note on time: Groq's free tier allows about 8,000 tokens per minute per model, and one fresh
answer uses about 3,500. From the 5th case on, the Groq SDK waits for the limit to reset, so those
times (about 7 s) measure the quota, not the app; the first four cases (0.7–1.5 s) show the
unthrottled speed. Cached answers do not call the LLM.
