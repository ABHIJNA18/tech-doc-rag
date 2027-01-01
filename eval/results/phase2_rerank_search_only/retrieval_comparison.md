# Search-only comparison: phase2_rerank_search_only

42 answerable golden questions, top 5 chunks per method. No answers generated; the evidence chunks from the golden set are located in each method's results.

## Overall

| Method | hit@1 | hit@3 | hit@5 | MRR | Evidence recall | All evidence found (multi-fact) | Search time p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| hybrid | 69% | 90% | 98% | 0.804 | 0.976 | 100% | 0.17s / 0.45s |
| hybrid_rerank | 90% | 100% | 100% | 0.948 | 1.000 | 100% | 0.61s / 0.72s |

## What the reranker was given

- hybrid_rerank: 28.6 candidates per question on average; evidence not among them: none; 520054 tokens billed ($0.0260); 252.3s spent on retries (not part of the search time)

## By question type (hit@1 / hit@5 / MRR)

| Type | n | hybrid | hybrid_rerank |
| --- | --- | --- | --- |
| api_fact | 8 | 62% / 88% / 0.713 | 100% / 100% / 1.000 |
| exact_identifier | 7 | 57% / 100% / 0.743 | 86% / 100% / 0.929 |
| how_to | 7 | 71% / 100% / 0.857 | 100% / 100% / 1.000 |
| faq | 6 | 83% / 100% / 0.917 | 100% / 100% / 1.000 |
| paraphrased | 6 | 67% / 100% / 0.756 | 50% / 100% / 0.722 |
| multi_chunk | 5 | 60% / 100% / 0.767 | 100% / 100% / 1.000 |
| definition | 3 | 100% / 100% / 1.000 | 100% / 100% / 1.000 |

## Per question: rank of the first evidence chunk (– = not in the top 5)

Changes are relative to hybrid. Only questions where some method differs are listed.

| Question | Type | hybrid | hybrid_rerank | Changes |
| --- | --- | --- | --- | --- |
| q01 | exact_identifier | 5 | 2 | hybrid_rerank better |
| q02 | api_fact | 2 | 1 | hybrid_rerank better |
| q04 | paraphrased | 3 | 2 | hybrid_rerank better |
| q23 | exact_identifier | 2 | 1 | hybrid_rerank better |
| q24 | how_to | 2 | 1 | hybrid_rerank better |
| q27 | paraphrased | 1 | 3 | hybrid_rerank worse |
| q28 | multi_chunk | 2 | 1 | hybrid_rerank better |
| q31 | exact_identifier | 2 | 1 | hybrid_rerank better |
| q34 | api_fact | 5 | 1 | hybrid_rerank better |
| q36 | how_to | 2 | 1 | hybrid_rerank better |
| q37 | faq | 2 | 1 | hybrid_rerank better |
| q41 | api_fact | – | 1 | hybrid_rerank better |
| q45 | paraphrased | 5 | 2 | hybrid_rerank better |
| q46 | multi_chunk | 3 | 1 | hybrid_rerank better |
