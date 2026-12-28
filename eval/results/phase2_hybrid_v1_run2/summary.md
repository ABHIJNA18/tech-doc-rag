# Evaluation summary: phase2_hybrid_v1_run2

Graded 50/50 questions (42 answerable, 8 unanswerable). Judge: claude-sonnet-5-5.

| Metric | Score |
| --- | --- |
| hit@1 | 69% |
| hit@3 | 90% |
| hit@5 | 98% |
| MRR | 0.804 |
| Evidence recall | 0.976 |
| All evidence found (multi-fact questions) | 100% |
| Faithfulness (RAGAS) | 0.958 |
| Answer recall (golden facts found) | 0.859 |
| Context recall (RAGAS) | 0.976 |
| Required terms present | 91% |
| Cites an evidence chunk | 98% |
| Refusal accuracy (unanswerable) | 100% |
| False refusal rate (answerable) | 2% |
| Answers with invalid citation numbers | 0 |

## Cost and latency

- Answer LLM: $0.00086 per answer, latency p50 1.716s, p95 2.477s
- Judge: claude-sonnet-5-5 (effort low), $2.0706 for 276 calls (89.7s); calls per model: {'claude-sonnet-5-5': 276}

## By question type

| Type | n | hit@1 | hit@5 | MRR | Faithfulness | Answer recall | Declined |
| --- | --- | --- | --- | --- | --- | --- | --- |
| api_fact | 8 | 62% | 88% | 0.713 | 0.958 | 0.811 | 12% |
| exact_identifier | 7 | 57% | 100% | 0.743 | 0.964 | 0.936 | 0% |
| how_to | 7 | 71% | 100% | 0.857 | 0.945 | 0.896 | 0% |
| faq | 6 | 83% | 100% | 0.917 | 0.972 | 0.860 | 0% |
| paraphrased | 6 | 67% | 100% | 0.756 | 1.000 | 0.722 | 0% |
| multi_chunk | 5 | 60% | 100% | 0.767 | 0.923 | 0.888 | 0% |
| definition | 3 | 100% | 100% | 1.000 | 0.917 | 0.943 | 0% |
| unanswerable | 8 | – | – | – | – | – | 100% |

Declined: share of answers that said the docs do not cover it (good for unanswerable questions, a false refusal otherwise).

## Questions that lost marks

- q01 (exact_identifier): evidence at rank 5; answer recall 0.80; missing terms ['RATE_LIMIT_EXCEEDED']
- q02 (api_fact): evidence at rank 2
- q04 (paraphrased): evidence at rank 3
- q08 (how_to): answer recall 0.67; faithfulness 0.89
- q09 (api_fact): answer recall 0.60
- q12 (how_to): faithfulness 0.80
- q13 (multi_chunk): answer recall 0.75; faithfulness 0.90
- q14 (multi_chunk): answer recall 0.89
- q17 (exact_identifier): faithfulness 0.75
- q19 (unanswerable): faithfulness 0.50
- q23 (exact_identifier): evidence at rank 2
- q24 (how_to): evidence at rank 2
- q25 (faq): answer recall 0.33
- q28 (multi_chunk): evidence at rank 2
- q29 (definition): faithfulness 0.75
- q31 (exact_identifier): evidence at rank 2; answer recall 0.75
- q34 (api_fact): evidence at rank 5; answer recall 0.75; faithfulness 0.67
- q35 (how_to): faithfulness 0.93
- q36 (how_to): evidence at rank 2; answer recall 0.60
- q37 (faq): evidence at rank 2
- q38 (paraphrased): answer recall 0.33
- q39 (multi_chunk): answer recall 0.80
- q41 (api_fact): evidence not retrieved in top 5; evidence 0/1; false refusal; answer recall 0.14; missing terms ['1024x1024', '1024x1792', '1792x1024']
- q44 (faq): answer recall 0.83; faithfulness 0.83
- q45 (paraphrased): evidence at rank 5; answer recall 0.00
- q46 (multi_chunk): evidence at rank 3; faithfulness 0.71
- q47 (definition): answer recall 0.83
