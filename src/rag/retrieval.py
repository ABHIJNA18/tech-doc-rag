# ---------------------------------------------------------
# retrieval.py
#
# Finding the chunks that are most relevant to a question.
#
# Retrieval methods are interchangeable: each one is a class with a
# `name` and a `search(question, k)` method returning RetrievedChunk
# objects, registered in RETRIEVERS under its name. The rest of the
# system (generation, API, evaluation) only calls `retrieve()`, which
# picks a method by name. That lets the evaluation compare methods
# one at a time, e.g.:
#
#     retrieve(question, mode="vector")         # phase 1 baseline
#     retrieve(question, mode="hybrid")         # phase 2
#     retrieve(question, mode="hybrid_rerank")  # phase 2
#
# Implemented so far:
#   - "vector": semantic search in Chroma (embedding similarity)
#   - "bm25":   keyword search (matching words, rare words count more)
#   - "hybrid": both of the above, merged with Reciprocal Rank Fusion
#   - "hybrid_rerank": all chunks found by both searches, put in a new
#               order by a reranker model (see reranker.py)
# ---------------------------------------------------------

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Protocol

from rank_bm25 import BM25Okapi

from rag import config
from rag.documents import chunk_to_document, document_to_chunk, load_chunks
from rag.keyword_tokenizer import tokenize_for_keyword_search
from rag.reranker import CohereReranker
from rag.tracing import observe, update_current_span
from rag.vectorstore import make_embeddings, open_vector_store


@dataclass
class RetrievedChunk:
    """
    One search result: the chunk record (with real lists, ready for
    citations), its relevance score (higher = more relevant) and its
    rank (1 = best).

    Hybrid results also keep each method's own rank and score in
    scores_by_method, e.g. {"vector": {"rank": 3, "score": 0.595},
    "bm25": {"rank": 1, "score": 14.2}}: the fused score only reflects
    positions, so a later "nothing relevant found" check needs the
    vector similarity. Reranked results also have a "hybrid" entry: the
    position before reranking. Empty for single-method results.
    """

    chunk: dict[str, Any]
    score: float
    rank: int
    retriever: str
    scores_by_method: dict[str, dict[str, float]] = field(default_factory=dict)

    # Gives a short version of this result for traces and logs.
    def summary(self) -> dict[str, Any]:
        """
        Compact view for traces and logs.
        """

        header = self.chunk["text"].split("\n", 1)[0]
        compact_view = {
            "rank": self.rank,
            "score": round(self.score, 4),
            "chunk_id": self.chunk["chunk_id"],
            "source_url": self.chunk["source_url"],
            "header": header,
        }

        if self.scores_by_method:
            compact_view["scores_by_method"] = self.scores_by_method

        return compact_view


class Retriever(Protocol):
    """
    What every retrieval method provides.
    """

    name: str

    def search(self, question: str, k: int) -> list[RetrievedChunk]: ...


# ---------------------------------------------------------
# Retrieval methods
# ---------------------------------------------------------


class VectorRetriever:
    """
    Semantic search: the question is embedded with the same model as
    the chunks, and Chroma returns the chunks with the closest vectors.
    Chroma reports cosine distance (lower = closer); the score here
    is similarity = 1 - distance (higher = more relevant).
    """

    name = "vector"

    def __init__(self) -> None:
        # Question embeddings are not cached (questions are new).
        self.vector_store = open_vector_store(make_embeddings(cached=False))

    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        results = self.vector_store.similarity_search_with_score(question, k=k)

        return [
            RetrievedChunk(chunk=document_to_chunk(document), score=1 - distance, rank=rank, retriever=self.name)
            for rank, (document, distance) in enumerate(results, 1)
        ]


class BM25Retriever:
    """
    Keyword search with BM25: a chunk scores high when it contains the
    question's words, especially rare ones ("429" counts far more than
    "error"), with diminishing returns for repeats and no advantage
    for simply being long. Library defaults: k1=1.5, b=0.75.

    The keyword index is built in memory from chunks.jsonl when the
    retriever is created (well under a second for our 439 chunks);
    nothing is stored on disk. Text is cut into words by
    tokenize_for_keyword_search (see keyword_tokenizer.py), and the
    chunk text includes its header line, so product and page names
    can match too.

    Chunks that share no word with the question (score 0) are never
    returned, so a search can return fewer than k chunks.
    """

    name = "bm25"

    # Reads all chunks and builds the keyword index from their text.
    def __init__(self) -> None:
        # Round trip through a Document so the chunk records have
        # exactly the same fields as the ones vector search returns.
        self.chunks = [document_to_chunk(chunk_to_document(chunk)) for chunk in load_chunks(config.CHUNKS_FILE)]
        self.keyword_index = BM25Okapi([tokenize_for_keyword_search(chunk["text"]) for chunk in self.chunks])

    # Scores every chunk against the question's words and returns the k best matches.
    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        chunk_scores = self.keyword_index.get_scores(tokenize_for_keyword_search(question))
        # Highest score first; equal scores keep the chunks.jsonl order.
        best_positions = sorted(range(len(self.chunks)), key=lambda position: -chunk_scores[position])

        matching_positions = [position for position in best_positions if chunk_scores[position] > 0][:k]

        return [
            RetrievedChunk(chunk=self.chunks[position], score=float(chunk_scores[position]), rank=rank, retriever=self.name)
            for rank, position in enumerate(matching_positions, 1)
        ]


# Merges several ranked result lists into one, rewarding chunks that rank well in more than one list.
def reciprocal_rank_fusion(
    results_by_method: dict[str, list[RetrievedChunk]],
    k: int,
    rrf_constant: int,
    retriever_name: str = "hybrid",
) -> list[RetrievedChunk]:
    """
    Reciprocal Rank Fusion (RRF): each list gives a chunk
    1 / (rrf_constant + rank) points, and a chunk's fused score is the
    sum over the lists it appears in. Only positions count, so scores
    on different scales (cosine similarity, BM25) can be combined.

    Example with rrf_constant=60: rank 1 in one list and rank 3 in the
    other gives 1/61 + 1/63 = 0.0323, which beats rank 1 in a single
    list (1/61 = 0.0164). The constant keeps the gap between positions
    small, so agreement between the lists matters more than one list's
    top spot.

    Equal fused scores are ordered by the rank in the first list of
    results_by_method, then by chunk_id, so the result never changes
    between runs. Returns the k best, with each method's rank and
    score in scores_by_method.
    """

    fused_by_chunk_id: dict[str, dict[str, Any]] = {}

    for method_name, method_results in results_by_method.items():
        for result in method_results:
            chunk_id = result.chunk["chunk_id"]
            entry = fused_by_chunk_id.setdefault(chunk_id, {"chunk": result.chunk, "score": 0.0, "scores_by_method": {}})
            entry["score"] += 1 / (rrf_constant + result.rank)
            entry["scores_by_method"][method_name] = {"rank": result.rank, "score": round(result.score, 4)}

    first_method_name = next(iter(results_by_method), None)

    # Sort key: highest fused score, then best rank in the first list, then chunk_id.
    def fused_order(item: tuple[str, dict[str, Any]]) -> tuple[float, float, str]:
        chunk_id, entry = item
        first_method_rank = entry["scores_by_method"].get(first_method_name, {}).get("rank", float("inf"))
        return (-entry["score"], first_method_rank, chunk_id)

    best_entries = sorted(fused_by_chunk_id.items(), key=fused_order)[:k]

    return [
        RetrievedChunk(
            chunk=entry["chunk"],
            score=entry["score"],
            rank=rank,
            retriever=retriever_name,
            scores_by_method=entry["scores_by_method"],
        )
        for rank, (_, entry) in enumerate(best_entries, 1)
    ]


class HybridRetriever:
    """
    Vector search and BM25 together: each fetches its own top
    config.HYBRID_CANDIDATES_PER_METHOD chunks (20), the two lists are
    merged with Reciprocal Rank Fusion (config.RRF_CONSTANT, 60), and
    the k best go to the LLM. Vector search finds chunks with the same
    meaning, BM25 the ones with the same exact words (identifiers,
    error codes), and chunks both of them like rise to the top.

    The fused score only reflects positions (about 0.01-0.03), so it
    says nothing about how relevant the best chunk is; each result
    keeps the vector similarity and BM25 score in scores_by_method.
    Ties are broken by vector rank.
    """

    name = "hybrid"

    # Reuses the vector and keyword retrievers (each is only set up once).
    def __init__(self) -> None:
        self.vector_retriever = get_retriever(VectorRetriever.name)
        self.keyword_retriever = get_retriever(BM25Retriever.name)

    # Runs both searches and merges them into one list without duplicates, keeping every chunk found.
    def collect_candidates(self, question: str, candidates_per_method: int) -> list[RetrievedChunk]:
        """
        With 20 per method this gives 20 to 40 chunks: 20 when both
        searches found the same ones, 40 when they share none.
        """

        return reciprocal_rank_fusion(
            {
                VectorRetriever.name: self.vector_retriever.search(question, candidates_per_method),
                BM25Retriever.name: self.keyword_retriever.search(question, candidates_per_method),
            },
            k=2 * candidates_per_method,
            rrf_constant=config.RRF_CONSTANT,
            retriever_name=self.name,
        )

    # Returns the k best chunks of the merged list.
    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        return self.collect_candidates(question, max(k, config.HYBRID_CANDIDATES_PER_METHOD))[:k]


@dataclass
class RerankedSearch:
    """
    One reranked search with the details the search comparison reports:
    which chunks the reranker got to see, tokens billed by Cohere, and
    time lost to retries (e.g. a rate limit).
    """

    results: list[RetrievedChunk]
    candidate_chunk_ids: list[str]
    billed_input_tokens: int = 0
    retry_wait_seconds: float = 0.0


class HybridRerankRetriever:
    """
    Hybrid search followed by a reranker:

      1. vector search and BM25 each fetch 20 chunks
         (config.HYBRID_CANDIDATES_PER_METHOD)
      2. the two lists are merged and duplicates removed (20-40 chunks)
      3. the reranker reads the question with each of them and scores
         how relevant it is
      4. the k best scores go to the LLM

    ALL merged chunks are scored, not only hybrid's own top k: a
    reranker can only reorder what it is given, so a chunk that hybrid
    ranked low still gets a chance.

    The score is Cohere's relevance score (0 to 1). scores_by_method
    keeps the vector, BM25 and hybrid ranks, to show what moved. Equal
    scores keep the hybrid order.
    """

    name = "hybrid_rerank"

    # Reuses the hybrid search and sets up the reranker (tests pass their own fakes).
    def __init__(self, hybrid_retriever: HybridRetriever | None = None, reranker: CohereReranker | None = None) -> None:
        # The reranker first: a missing key should fail before anything is loaded.
        self.reranker = reranker or CohereReranker()
        self.hybrid_retriever = hybrid_retriever or get_retriever(HybridRetriever.name)

    # Collects the candidates, scores them all with the reranker and keeps the k best.
    def search_with_details(self, question: str, k: int) -> RerankedSearch:
        candidates = self.hybrid_retriever.collect_candidates(question, max(k, config.HYBRID_CANDIDATES_PER_METHOD))

        if not candidates:
            return RerankedSearch(results=[], candidate_chunk_ids=[])

        rerank_response = self.reranker.score_texts(question, [candidate.chunk["text"] for candidate in candidates])

        # Highest relevance first; candidates are in hybrid order, and sorting keeps that order for equal scores.
        scored_candidates = sorted(
            zip(candidates, rerank_response.relevance_scores, strict=True),
            key=lambda candidate_and_score: -candidate_and_score[1],
        )

        return RerankedSearch(
            results=[
                RetrievedChunk(
                    chunk=candidate.chunk,
                    score=relevance_score,
                    rank=rank,
                    retriever=self.name,
                    scores_by_method={
                        **candidate.scores_by_method,
                        HybridRetriever.name: {"rank": candidate.rank, "score": round(candidate.score, 4)},
                    },
                )
                for rank, (candidate, relevance_score) in enumerate(scored_candidates[:k], 1)
            ],
            candidate_chunk_ids=[candidate.chunk["chunk_id"] for candidate in candidates],
            billed_input_tokens=rerank_response.billed_input_tokens,
            retry_wait_seconds=rerank_response.retry_wait_seconds,
        )

    # Returns the k best chunks after reranking.
    def search(self, question: str, k: int) -> list[RetrievedChunk]:
        return self.search_with_details(question, k).results


# Name -> retrieval method.
RETRIEVERS: dict[str, type] = {
    VectorRetriever.name: VectorRetriever,
    BM25Retriever.name: BM25Retriever,
    HybridRetriever.name: HybridRetriever,
    HybridRerankRetriever.name: HybridRerankRetriever,
}


# Lists the settings a retrieval mode uses, so evaluation runs can record them.
def retrieval_settings(mode: str) -> dict[str, Any]:
    hybrid_settings = {
        "hybrid_candidates_per_method": config.HYBRID_CANDIDATES_PER_METHOD,
        "rrf_constant": config.RRF_CONSTANT,
    }

    if mode == HybridRetriever.name:
        return hybrid_settings

    if mode == HybridRerankRetriever.name:
        return {**hybrid_settings, "reranker_model": config.RERANKER_MODEL}

    return {}


@lru_cache(maxsize=None)
def get_retriever(mode: str) -> Retriever:
    """
    The retriever for a mode, created once and then reused (opening
    Chroma and setting up the embedder takes a moment).
    """

    if mode not in RETRIEVERS:
        raise ValueError(f"Unknown retrieval mode {mode!r}. Available: {', '.join(RETRIEVERS)}")

    return RETRIEVERS[mode]()


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------


@observe(name="retrieve", as_type="retriever", capture_output=False)
def retrieve(question: str, k: int | None = None, mode: str | None = None) -> list[RetrievedChunk]:
    """
    The top k chunks for a question, using the given retrieval mode
    (default: config.RETRIEVAL_MODE). Traced in Langfuse as a
    "retrieve" step with the mode, k and a summary of the results.
    """

    k = k or config.TOP_K
    mode = mode or config.RETRIEVAL_MODE

    results = get_retriever(mode).search(question, k)

    update_current_span(
        metadata={"mode": mode, "k": k},
        output=[result.summary() for result in results],
    )

    return results
