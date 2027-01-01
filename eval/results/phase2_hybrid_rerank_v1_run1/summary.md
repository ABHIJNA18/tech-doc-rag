# Evaluation summary: phase2_hybrid_rerank_v1_run1

Graded 50/50 questions (42 answerable, 8 unanswerable). Judge: claude-sonnet-5-5.

| Metric | Score |
| --- | --- |
| hit@1 | 90% |
| hit@3 | 100% |
| hit@5 | 100% |
| MRR | 0.948 |
| Evidence recall | 1.000 |
| All evidence found (multi-fact questions) | 100% |
| Faithfulness (RAGAS) | 0.978 |
| Answer recall (golden facts found) | 0.899 |
| Context recall (RAGAS) | 1.000 |
| Required terms present | 96% |
| Cites an evidence chunk | 100% |
| Refusal accuracy (unanswerable) | 100% |
| False refusal rate (answerable) | 0% |
| Answers with invalid citation numbers | 0 |

## Cost and latency

- Answer LLM: $0.00256 per answer, latency p50 1.988s, p95 65.057s
- Judge: claude-sonnet-5-5 (effort low), $2.2114 for 276 calls (83.4s); calls per model: {'claude-sonnet-5-5': 276}

## By question type

| Type | n | hit@1 | hit@5 | MRR | Faithfulness | Answer recall | Declined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| api_fact | 8 | 100% | 100% | 1.000 | 1.000 | 0.959 | 0% |
| exact_identifier | 7 | 86% | 100% | 0.929 | 0.929 | 0.857 | 0% |
| how_to | 7 | 100% | 100% | 1.000 | 0.971 | 0.903 | 0% |
| faq | 6 | 100% | 100% | 1.000 | 0.979 | 0.945 | 0% |
| paraphrased | 6 | 50% | 100% | 0.722 | 1.000 | 0.847 | 0% |
| multi_chunk | 5 | 100% | 100% | 1.000 | 0.980 | 0.876 | 0% |
| definition | 3 | 100% | 100% | 1.000 | 1.000 | 0.877 | 0% |
| unanswerable | 8 | – | – | – | – | – | 100% |

Declined: share of answers that said the docs do not cover it (good for unanswerable questions, a false refusal otherwise).

## Questions that lost marks

- q01 (exact_identifier): evidence at rank 2; answer recall 0.50; missing terms ['RATE_LIMIT_EXCEEDED']
- q04 (paraphrased): evidence at rank 2
- q06 (faq): faithfulness 0.88
- q08 (how_to): answer recall 0.60
- q09 (api_fact): answer recall 0.67
- q12 (how_to): answer recall 0.86
- q13 (multi_chunk): answer recall 0.88; faithfulness 0.90
- q17 (exact_identifier): answer recall 0.75
- q19 (unanswerable): faithfulness 0.60
- q27 (paraphrased): evidence at rank 3
- q28 (multi_chunk): answer recall 0.67
- q29 (definition): answer recall 0.80
- q31 (exact_identifier): answer recall 0.75; faithfulness 0.50
- q35 (how_to): faithfulness 0.94
- q36 (how_to): faithfulness 0.86
- q38 (paraphrased): answer recall 0.33
- q39 (multi_chunk): answer recall 0.83
- q43 (how_to): answer recall 0.86
- q44 (faq): answer recall 0.67
- q45 (paraphrased): evidence at rank 2; answer recall 0.75
- q47 (definition): answer recall 0.83
