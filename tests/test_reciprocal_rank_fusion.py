# ---------------------------------------------------------
# test_reciprocal_rank_fusion.py
#
# Checks the arithmetic and ordering of Reciprocal Rank Fusion, the
# step that merges the vector-search and BM25 result lists in hybrid
# search: points per list = 1 / (60 + rank), summed per chunk.
# Uses small made-up result lists; nothing is searched.
#
# Run (from the repository root, no API calls):
#   .venv/bin/python -m unittest discover -s tests -v
# ---------------------------------------------------------

import os
import sys
import unittest
from pathlib import Path

# Tracing off, so tests never send anything to Langfuse.
os.environ["LANGFUSE_PUBLIC_KEY"] = ""
os.environ["LANGFUSE_SECRET_KEY"] = ""

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.retrieval import RetrievedChunk, reciprocal_rank_fusion  # noqa: E402


# Builds a ranked result list from chunk IDs (first ID = rank 1), like one search method would return.
def ranked_results(method_name: str, chunk_ids: list[str]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk={"chunk_id": chunk_id}, score=1.0 / rank, rank=rank, retriever=method_name)
        for rank, chunk_id in enumerate(chunk_ids, 1)
    ]


# Merges a vector list and a BM25 list with the standard constant 60.
def fuse(vector_ids: list[str], bm25_ids: list[str], k: int = 5) -> list[RetrievedChunk]:
    return reciprocal_rank_fusion(
        {"vector": ranked_results("vector", vector_ids), "bm25": ranked_results("bm25", bm25_ids)},
        k=k,
        rrf_constant=60,
    )


class ReciprocalRankFusionTests(unittest.TestCase):
    # The worked example: A is 3rd in vector and 1st in BM25, so it beats B (1st in vector only) and C (2nd in BM25 only).
    def test_chunk_liked_by_both_lists_wins(self):
        fused = fuse(vector_ids=["B", "X", "A"], bm25_ids=["A", "C"])
        fused_by_id = {result.chunk["chunk_id"]: result for result in fused}

        self.assertEqual([result.chunk["chunk_id"] for result in fused[:2]], ["A", "B"])
        self.assertAlmostEqual(fused_by_id["A"].score, 1 / 61 + 1 / 63)
        self.assertAlmostEqual(fused_by_id["B"].score, 1 / 61)
        self.assertAlmostEqual(fused_by_id["C"].score, 1 / 62)

    # Each fused result remembers its rank in every list it came from.
    def test_scores_by_method_keeps_both_ranks(self):
        fused = fuse(vector_ids=["B", "X", "A"], bm25_ids=["A", "C"])
        fused_by_id = {result.chunk["chunk_id"]: result for result in fused}

        self.assertEqual(fused_by_id["A"].scores_by_method["vector"]["rank"], 3)
        self.assertEqual(fused_by_id["A"].scores_by_method["bm25"]["rank"], 1)
        self.assertEqual(set(fused_by_id["C"].scores_by_method), {"bm25"})  # C was only found by BM25

    # Equal scores are ordered by vector rank (the first list), so the result never changes.
    def test_ties_are_broken_by_vector_rank(self):
        fused = fuse(vector_ids=["P", "Q"], bm25_ids=["Q", "P"])

        self.assertAlmostEqual(fused[0].score, fused[1].score)
        self.assertEqual([result.chunk["chunk_id"] for result in fused], ["P", "Q"])

    # Only the k best are kept, ranked 1..k, and labelled as hybrid results.
    def test_keeps_only_k_results(self):
        fused = fuse(vector_ids=["A", "B", "C", "D"], bm25_ids=["E", "F", "G", "H"], k=5)

        self.assertEqual(len(fused), 5)
        self.assertEqual([result.rank for result in fused], [1, 2, 3, 4, 5])
        self.assertTrue(all(result.retriever == "hybrid" for result in fused))

    # Fewer candidates than k (e.g. BM25 found nothing) still works.
    def test_fewer_candidates_than_k(self):
        fused = fuse(vector_ids=["A", "B"], bm25_ids=[], k=5)

        self.assertEqual([result.chunk["chunk_id"] for result in fused], ["A", "B"])

    # A chunk found by both lists appears only once.
    def test_no_duplicate_chunks(self):
        fused = fuse(vector_ids=["A", "B", "C"], bm25_ids=["C", "B", "A"])
        chunk_ids = [result.chunk["chunk_id"] for result in fused]

        self.assertEqual(len(chunk_ids), len(set(chunk_ids)))


if __name__ == "__main__":
    unittest.main()
