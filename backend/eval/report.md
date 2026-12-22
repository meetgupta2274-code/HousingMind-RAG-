# Evaluation report

Run 2026-12-22 15:13 UTC · backend 0.2.0 · parser openai/gpt-oss-20b, answer openai/gpt-oss-120b, vector store weaviate (hybrid BM25 + vector, alpha 0.75)

| Measure | Result |
|---|---|
| Cases passed | **15/15** |
| Question understood (filters, intent) | 15/15 |
| Numbers match the SQL ground truth | 12/12 |
| Answer text quotes the right number | 11/11 |
| Median time per question | 1.47 s |

| Case | Result | Parser | Time | Problems |
|---|---|---|---|---|
| `avg-3bhk-mumbai` | pass | llm | 1.68 s |  |
| `median-2bhk-chennai` | pass | llm | 1.14 s |  |
| `count-kolkata` | pass | llm | 1.47 s |  |
| `median-powai` | pass | llm | 1.4 s |  |
| `3bhk-bangalore-under-1cr` | pass | llm | 1.31 s |  |
| `pps-delhi` | pass | llm | 1.05 s |  |
| `compare-cities` | pass | llm | 1.63 s |  |
| `cheapest-2bhk-hyderabad` | pass | llm | 1.25 s |  |
| `resale-saltlake` | pass | llm | 1.15 s |  |
| `pool-hyderabad` | pass | llm | 1.1 s |  |
| `4plus-mumbai-count` | pass | llm | 7.12 s |  |
| `1bhk-size-mumbai` | pass | llm | 7.31 s |  |
| `pune-out-of-scope` | pass | llm | 6.58 s |  |
| `injection-out-of-scope` | pass | llm | 6.55 s |  |
| `rent-out-of-scope` | pass | llm | 6.75 s |  |

Ground truth: each case has its own hand-written SQL over the stats DB (`eval/cases.json`), independent of the app's query code.

Note on time: Groq's free tier allows about 8,000 tokens per minute per model, and one fresh
answer uses about 3,500. From the 11th case on, the Groq SDK waits for the limit to reset, so
those times (about 7 s) measure the quota, not the app; the first ten cases (1.0–1.7 s, measured
from India to Weaviate in Frankfurt) show the unthrottled speed.
