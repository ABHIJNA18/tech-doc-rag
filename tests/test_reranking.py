# ---------------------------------------------------------
# test_reranking.py
#
# Checks the hybrid_rerank mode and the Cohere client without calling
# Cohere or searching anything: the candidates are small made-up lists,
# and the client talks to a fake Cohere that returns prepared replies.
#
# Run (from the repository root, no API calls):
#   .venv/bin/python -m unittest discover -s tests -v
# ---------------------------------------------------------

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

# Tracing off, so tests never send anything to Langfuse.
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

from rag import config  # noqa: E402
from rag.reranker import CohereReranker, RerankerError, RerankResponse, retry_wait_seconds  # noqa: E402
from rag.retrieval import HybridRerankRetriever, HybridRetriever, RetrievedChunk  # noqa: E402


# Builds a ranked result list from chunk IDs (first ID = rank 1), like one search method would return.
def ranked_results(method_name: str, chunk_ids: list[str]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk={"chunk_id": chunk_id, "text": f"text of {chunk_id}"}, score=1.0 / rank, rank=rank, retriever=method_name
        )
        for rank, chunk_id in enumerate(chunk_ids, 1)
    ]


class FakeSearch:
    """
    Stands in for vector search or BM25: returns the first k prepared chunks.
    """

    # Remembers the prepared chunk order.
    def __init__(self, name: str, chunk_ids: list[str]) -> None:
        self.name = name
        self.chunk_ids = chunk_ids

    # Returns the first k prepared chunks, whatever the question is.
    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        return ranked_results(self.name, self.chunk_ids[:k])


class FakeReranker:
    """
    Gives each text a prepared score and remembers which texts it got.
    """

    # Remembers the prepared scores; chunks not listed get 0.
    def __init__(self, score_by_chunk_id: dict[str, float]) -> None:
        self.score_by_text = {f"text of {chunk_id}": score for chunk_id, score in score_by_chunk_id.items()}
        self.received_texts: list[str] = []

    # Looks up the prepared score of every text.
    def score_texts(self, question: str, texts: list[str]) -> RerankResponse:
        self.received_texts = texts
        return RerankResponse([self.score_by_text.get(text, 0.0) for text in texts], 100, 0.1, 0.0)


# Builds a hybrid search on top of two prepared result lists.
def hybrid_search(vector_ids: list[str], bm25_ids: list[str]) -> HybridRetriever:
    searches = {"vector": FakeSearch("vector", vector_ids), "bm25": FakeSearch("bm25", bm25_ids)}

    with mock.patch("rag.retrieval.get_retriever", side_effect=searches.get):
        return HybridRetriever()


class HybridRerankTests(unittest.TestCase):
    # The reranker's scores decide the final order, and only the k best are kept.
    def test_order_follows_reranker_scores(self):
        reranker = FakeReranker({"A": 0.1, "B": 0.5, "C": 0.9})
        results = HybridRerankRetriever(hybrid_search(["A", "B", "C"], ["A", "B", "C"]), reranker).search("question", 2)

        self.assertEqual([result.chunk["chunk_id"] for result in results], ["C", "B"])
        self.assertEqual([result.rank for result in results], [1, 2])
        self.assertEqual([result.score for result in results], [0.9, 0.5])
        self.assertTrue(all(result.retriever == "hybrid_rerank" for result in results))

    # 20 + 20 different chunks: all 40 are scored, and even the last one can win.
    def test_every_merged_candidate_is_scored(self):
        vector_ids = [f"V{number}" for number in range(30)]
        bm25_ids = [f"K{number}" for number in range(30)]
        reranker = FakeReranker({"K19": 0.9})

        with mock.patch.object(config, "HYBRID_CANDIDATES_PER_METHOD", 20):
            search = HybridRerankRetriever(hybrid_search(vector_ids, bm25_ids), reranker).search_with_details("question", 5)

        self.assertEqual(len(reranker.received_texts), 40)
        self.assertEqual(len(search.candidate_chunk_ids), 40)
        self.assertEqual(len(search.results), 5)
        self.assertEqual(search.results[0].chunk["chunk_id"], "K19")

    # A chunk found by both searches is sent to the reranker once.
    def test_duplicates_are_removed_before_reranking(self):
        reranker = FakeReranker({})
        HybridRerankRetriever(hybrid_search(["A", "B"], ["B", "C"]), reranker).search("question", 5)

        self.assertEqual(sorted(reranker.received_texts), ["text of A", "text of B", "text of C"])

    # Equal scores keep the hybrid order (B is first there: both searches found it).
    def test_equal_scores_keep_hybrid_order(self):
        reranker = FakeReranker({"A": 0.5, "B": 0.5, "C": 0.5})
        results = HybridRerankRetriever(hybrid_search(["A", "B"], ["B", "C"]), reranker).search("question", 5)

        self.assertEqual([result.chunk["chunk_id"] for result in results], ["B", "A", "C"])

    # Each result still shows where vector search, BM25 and hybrid had ranked it.
    def test_earlier_ranks_are_kept(self):
        reranker = FakeReranker({"C": 0.9})
        best = HybridRerankRetriever(hybrid_search(["A", "B"], ["B", "C"]), reranker).search("question", 1)[0]

        self.assertEqual(set(best.scores_by_method), {"bm25", "hybrid"})  # vector search never found C
        self.assertEqual(best.scores_by_method["bm25"]["rank"], 2)
        self.assertEqual(best.scores_by_method["hybrid"]["rank"], 3)

    # Nothing found means nothing to rerank, so Cohere is not called.
    def test_no_candidates_skips_the_reranker(self):
        reranker = mock.Mock()

        self.assertEqual(HybridRerankRetriever(hybrid_search([], []), reranker).search("question", 5), [])
        reranker.score_texts.assert_not_called()


class CohereRerankerTests(unittest.TestCase):
    # Uses a made-up key, so the real one from .env is never touched.
    def setUp(self):
        key_patch = mock.patch.dict(os.environ, {"COHERE_API_KEY": "test-key"})
        key_patch.start()
        self.addCleanup(key_patch.stop)

    # Builds a client whose fake Cohere gives the prepared replies one after the other.
    def client_with_replies(self, replies: list) -> CohereReranker:
        self.sent_requests: list[httpx.Request] = []
        self.pauses: list[float] = []
        remaining_replies = iter(replies)

        # Records the request and returns (or raises) the next prepared reply.
        def fake_cohere(request: httpx.Request) -> httpx.Response:
            self.sent_requests.append(request)
            reply = next(remaining_replies)
            if isinstance(reply, Exception):
                raise reply
            return reply

        return CohereReranker(httpx.Client(transport=httpx.MockTransport(fake_cohere)), sleep=self.pauses.append)

    # A normal reply for two texts, best first, as Cohere sends it.
    def good_reply(self) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [{"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.2}],
                "meta": {"billed_units": {"input_tokens": 192}},
            },
        )

    # Scores come back in the order the texts were sent, and the request has the documented fields.
    def test_scores_are_matched_to_texts(self):
        response = self.client_with_replies([self.good_reply()]).score_texts("question", ["first", "second"])

        self.assertEqual(response.relevance_scores, [0.2, 0.8])
        self.assertEqual(response.billed_input_tokens, 192)
        self.assertEqual(
            json.loads(self.sent_requests[0].content),
            {"model": config.RERANKER_MODEL, "query": "question", "documents": ["first", "second"]},
        )
        self.assertEqual(self.sent_requests[0].headers["Authorization"], "Bearer test-key")

    # Rate limit, server error and lost connection are all retried.
    def test_temporary_failures_are_retried(self):
        client = self.client_with_replies(
            [
                httpx.Response(429, headers={"Retry-After": "7"}),
                httpx.Response(503),
                httpx.ConnectError("no connection"),
                self.good_reply(),
            ]
        )

        with mock.patch.object(config, "RERANKER_MAX_ATTEMPTS", 6):
            response = client.score_texts("question", ["first", "second"])

        self.assertEqual(response.relevance_scores, [0.2, 0.8])
        self.assertEqual(self.pauses, [7.0, 4.0, 8.0])

    # When Cohere keeps failing, there is an error, never a silent fallback.
    def test_gives_up_with_an_error(self):
        client = self.client_with_replies([httpx.Response(503), httpx.Response(503)])

        with mock.patch.object(config, "RERANKER_MAX_ATTEMPTS", 2), self.assertRaises(RerankerError):
            client.score_texts("question", ["first", "second"])

        self.assertEqual(len(self.sent_requests), 2)

    # A wrong key is not retried: trying again cannot help.
    def test_wrong_key_fails_at_once(self):
        client = self.client_with_replies([httpx.Response(401, json={"message": "invalid api token"})])

        with self.assertRaises(RerankerError):
            client.score_texts("question", ["first", "second"])

        self.assertEqual(len(self.sent_requests), 1)

    # A reply that leaves out a text is an error, so no chunk silently disappears.
    def test_missing_score_is_an_error(self):
        client = self.client_with_replies([self.good_reply()])

        with self.assertRaises(RerankerError):
            client.score_texts("question", ["first", "second", "third"])

    # Without a key the reranker cannot be set up.
    def test_missing_key_is_an_error(self):
        with mock.patch.dict(os.environ, {"COHERE_API_KEY": ""}), self.assertRaises(RerankerError):
            CohereReranker()

    # Pauses double each time, follow Cohere's Retry-After, and never exceed a minute.
    def test_retry_pauses(self):
        self.assertEqual([retry_wait_seconds(failed, None) for failed in (1, 2, 3)], [2.0, 4.0, 8.0])
        self.assertEqual(retry_wait_seconds(1, "12"), 12.0)
        self.assertEqual(retry_wait_seconds(1, "600"), 60.0)
        self.assertEqual(retry_wait_seconds(1, "Mon, 28 Dec 2026 17:00:00 GMT"), 2.0)


if __name__ == "__main__":
    unittest.main()
