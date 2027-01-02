# tech-doc-rag

A question-answering assistant for technical documentation. You ask a
support question in plain language, and it answers from the
documentation and cites the pages it used. If the documentation does
not contain the answer, it is instructed to say so instead of guessing.

It uses retrieval-augmented generation (RAG): search finds the most
relevant passages first, then a language model writes an answer from
those passages only. The documentation is a snapshot of 109 public
pages from a cloud provider, including guides, FAQs and API references.
This is a personal portfolio project and is not affiliated with the
provider.

I built a simple version first, then improved its search one step at a
time and measured each step on the same 50 questions. From the first
version to the current best one:

- The right passage is the **first search result for 90% of questions,
  up from 67%**.
- The answers contain **90% of the expected facts, up from 85%**.
- The assistant **no longer wrongly declines any question it could
  answer**, down from 5%.

## What I did

- **Prepared the documentation:** downloaded the pages, cleaned them,
  turned API specifications into readable text, and split everything
  into 439 passages ("chunks") that follow the structure of each page.
- **Built the assistant end to end:** search, cited answers, a
  command-line tool, a FastAPI backend and a React chat interface.
- **Built the evaluation:** 50 test questions with an answer key, a
  script that runs them, and a grader that scores search and answers
  separately.
- **Checked the grader itself:** I found that a standard metric was
  marking correct answers as wrong, and replaced it.
- **Improved the search in measured steps:** I added keyword search,
  combined it with vector search, then added a reranker.

## How it works

```text
question
   |
   v
search the 439 chunks   (vector, bm25, hybrid or hybrid_rerank)
   |
   v
best 5 chunks
   |
   v
language model writes the answer, citing its sources as [1], [2], ...
   |
   v
answer with links to the pages
```

## Types of retrieval

All four search methods are in the code and can be switched with one
setting.

| Mode | How it searches | Good at | Weak at |
| --- | --- | --- | --- |
| `vector` | Compares the meaning of the question with the meaning of each chunk (embeddings) | Questions worded differently from the docs | Exact names and error codes |
| `bm25` | Matches the words themselves; rare words count more | Exact names and error codes | Questions that use other words than the docs |
| `hybrid` | Runs both searches and merges the two lists with Reciprocal Rank Fusion, which rewards chunks that rank well in both | Finding the right chunk somewhere in the top 5 | Putting it first |
| `hybrid_rerank` | Takes 20 chunks from each search, removes duplicates, then a reranker model reads the question with each remaining chunk and picks the best 5 | Putting the right chunk first | Slower, and needs one more paid service |

`hybrid_rerank` gave the best results. The default setting is still
`vector`, which does not need a reranker API key.

## Results

Each score is the mean of two runs of all 50 questions. The documents,
prompt, answer model, answer key and grader model were the same for
every method, so only the search changed.

| Metric | What it measures | Vector | Hybrid | Hybrid + reranker |
| --- | --- | --- | --- | --- |
| hit@1 | The right chunk is the first result | 67% | 69% | **90%** |
| hit@5 | The right chunk is in the top 5 | 95% | 98% | **100%** |
| MRR | How high the right chunk ranks (1.0 = always first) | 0.767 | 0.804 | **0.948** |
| Context recall | Share of the expected facts present in the retrieved chunks | 0.949 | 0.976 | **1.000** |
| Answer recall | Share of the expected facts present in the answer | 0.846 | 0.846 | **0.899** |
| Faithfulness | Share of the answer's claims supported by the chunks | 0.983 | 0.968 | 0.974 |
| Refusal accuracy | Unanswerable questions correctly declined (8 questions) | 88% | **100%** | **100%** |
| False refusals | Answerable questions wrongly declined (42 questions) | 5% | 2% | **0%** |
| Median time per answer | Search and answer together | 1.2 s | 1.6 s | 2.0 s |

Answer recall and faithfulness moved by up to about 0.03 between two
runs of the same setup, so smaller differences are treated as noise. The
small changes in faithfulness are therefore not a real gain or loss.

BM25 on its own was only tested as a search method, without generating
answers: hit@1 64%, hit@5 88%, MRR 0.744.

### First result correct (hit@1), by question type

| Question type | Questions | Vector | Hybrid | Hybrid + reranker |
| --- | --- | --- | --- | --- |
| API facts | 8 | 62% | 62% | **100%** |
| Exact identifiers | 7 | 29% | 57% | **86%** |
| How-to | 7 | **100%** | 71% | **100%** |
| FAQ | 6 | 67% | 83% | **100%** |
| Paraphrased | 6 | **83%** | 67% | 50% |
| Needs several facts | 5 | 40% | 60% | **100%** |
| Definitions | 3 | 100% | 100% | 100% |

The groups are small, so one question can move a score by 12 to 33
percentage points.

## How the project improved, step by step

1. **Simple RAG with vector search.** This was the starting point. The
   right chunk was usually in the top 5, but for exact identifiers such
   as error codes it came first only 29% of the time. Two questions
   never got the right chunk, so the assistant wrongly declined them.

2. **A fixed evaluation.** I wrote 50 questions: 42 that the
   documentation answers and 8 that it does not. They cover different
   types, such as API facts, how-to questions and paraphrased questions.
   Every later change was measured against them.

3. **A fairer grader.** The standard RAGAS correctness metric gave some
   correct answers a score of 0, because it gave no credit for correct
   details missing from the answer key and never saw the question. I
   replaced it with answer recall, which checks each expected fact
   against the question and answer together. I also corrected six
   entries in the answer key. Then I graded the vector version as the
   baseline.

4. **Keyword search and hybrid search.** BM25 was added to catch exact
   names and codes, then merged with vector search. First-place hits for
   exact identifiers rose from 29% to 57%, and every question that needs
   several facts now had all of them in the top 5. Answer recall stayed
   at 0.846: the right chunk was being found, but often not ranked first.

5. **Reranking.** To fix the ranking, a Cohere reranker now scores all
   the merged chunks (about 29 per question). A cheap search-only test
   had to pass before I paid for full graded runs. hit@1 rose from 69%
   to 90%, and answer recall rose from 0.846 to 0.899.

## Known limitations

- **Paraphrased questions** are ranked first less often with the
  reranker (50%) than with vector search (83%). The right chunk is still
  in the top 3 for all of them, and there are only six.
- **The remaining errors are mostly in the answers, not the search.**
  The right chunk now always reaches the model, but it sometimes leaves
  out a detail or mixes up advice for similar errors.
- **The grader is a language model** and still misjudges a few answers.
  The same model graded every version, so the comparison stays fair.
- **The reranker adds time:** about 0.4 seconds per search. It costs
  about $0.0006 per question, on top of about $0.0026 for the answer.
  With a free trial key, rate limits also made a few test questions wait
  about a minute, which the median time does not show.
- **The documentation is a snapshot**, so it does not follow changes on
  the live site.

## Built with

| Part | Technology |
| --- | --- |
| Embeddings and vector store | OpenAI `text-embedding-3-small`, Chroma |
| Keyword search | BM25 (`rank_bm25`) with a custom tokenizer for identifiers |
| Reranker | Cohere `rerank-v5.0-pro` |
| Answers | OpenAI `gpt-5.4-mini` |
| Evaluation | RAGAS plus a custom answer recall metric, graded by Claude Sonnet 5.5 |
| Backend and frontend | FastAPI, React, TypeScript, Tailwind CSS |
| Tracing | Langfuse |

## Where things are

| Folder | Contents |
| --- | --- |
| `src/rag/` | Search methods, reranker, answer generation and settings |
| `scripts/` | Document preparation, index building, command-line tool and evaluation |
| `eval/` | The 50 questions and the saved results of every graded run |
| `configs/` | The prompt |
| `api/`, `frontend/` | Backend and chat interface |
| `tests/` | Unit tests |
