# ---------------------------------------------------------
# reranker.py
#
# Scores how well each candidate chunk answers a question, using
# Cohere's hosted Rerank model (config.RERANKER_MODEL).
#
# Vector search and BM25 judge the question and the chunks separately.
# A reranker reads the question and one chunk TOGETHER, which is slower
# but more accurate, so it is only used on the few chunks the first
# searches found (see HybridRerankRetriever in retrieval.py).
#
# The question and the candidate chunk texts are sent to Cohere:
#   POST https://api.cohere.com/v2/rerank
#   docs: https://docs.cohere.com/reference/rerank
# The key is read from COHERE_API_KEY (.env). It is called with httpx,
# which the project already uses, so no extra package is needed.
#
# When something goes wrong:
#   - no key: RerankerError as soon as the reranker is set up, so an
#     evaluation run stops before it spends anything
#   - rate limit (429), server error (5xx) or network problem: wait and
#     try again, up to config.RERANKER_MAX_ATTEMPTS times
#   - still failing, or any other error: RerankerError
# There is deliberately no fallback to the hybrid order: the results
# would be labelled "hybrid_rerank" without having been reranked.
# ---------------------------------------------------------

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from rag import config
from rag.tracing import observe, update_current_span

COHERE_RERANK_URL = "https://api.cohere.com/v2/rerank"

# Longest pause between two attempts. Cohere's limits are per minute, so
# waiting longer than that never helps.
MAX_RETRY_WAIT_SECONDS = 60.0


class RerankerError(RuntimeError):
    """
    The reranker could not score the chunks (missing key, or Cohere
    kept failing).
    """


@dataclass
class RerankResponse:
    """
    The scores for one question: relevance_scores[i] belongs to the
    i-th text that was sent (0 to 1, higher = more relevant).

    request_seconds is the time of the successful request only;
    retry_wait_seconds is everything lost to failed attempts and pauses
    before it, kept apart so that a rate limit does not look like a
    slow reranker.
    """

    relevance_scores: list[float]
    billed_input_tokens: int
    request_seconds: float
    retry_wait_seconds: float


# Tells whether a failed request is worth repeating (rate limit or a temporary server problem).
def is_temporary_failure(status_code: int) -> bool:
    return status_code == 429 or status_code >= 500


# Works out how long to pause before the next attempt: what Cohere asks for, else 2, 4, 8, ... seconds.
def retry_wait_seconds(failed_attempts: int, retry_after_header: str | None) -> float:
    try:
        requested_wait = float(retry_after_header) if retry_after_header else None
    except ValueError:
        requested_wait = None  # the header can also be a date; use our own pause then

    wait_seconds = requested_wait if requested_wait is not None else 2.0**failed_attempts

    return min(max(wait_seconds, 0.0), MAX_RETRY_WAIT_SECONDS)


# Reads the scores out of Cohere's reply and puts them back in the order the texts were sent.
def scores_in_sent_order(response_body: dict[str, Any], text_count: int) -> list[float]:
    """
    Cohere returns the results best first; "index" says which text each
    one belongs to. Every text must have exactly one score, otherwise a
    chunk would silently disappear from the results.
    """

    results = response_body.get("results") or []
    score_by_index = {result["index"]: float(result["relevance_score"]) for result in results}

    if len(results) != text_count or set(score_by_index) != set(range(text_count)):
        raise RerankerError(f"Cohere returned {len(results)} scores for {text_count} chunks.")

    return [score_by_index[index] for index in range(text_count)]


class CohereReranker:
    """
    Cohere's Rerank model behind one method, score_texts(). To try a
    different reranker later, write a class with the same method and
    use it in HybridRerankRetriever.
    """

    # Checks that the key is there and opens a connection that all questions share.
    def __init__(self, http_client: httpx.Client | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        """
        http_client and sleep are only passed by the tests, which use a
        fake Cohere and do not want to wait.
        """

        api_key = os.environ.get("COHERE_API_KEY", "").strip()

        if not api_key:
            raise RerankerError(
                "COHERE_API_KEY is not set. Add it to .env (see .env.example) to use the hybrid_rerank mode."
            )

        self.request_headers = {"Authorization": f"Bearer {api_key}"}
        self.http_client = http_client or httpx.Client(timeout=config.RERANKER_TIMEOUT_SECONDS)
        self.sleep = sleep

    # Asks Cohere how relevant each text is to the question, retrying temporary failures.
    @observe(name="rerank", capture_input=False, capture_output=False)
    def score_texts(self, question: str, texts: list[str]) -> RerankResponse:
        """
        All texts go in one request. top_n is left out on purpose, so
        Cohere returns a score for every text. Cohere cuts texts after
        4,096 tokens by default; our longest chunk has 800.
        """

        started = time.perf_counter()
        request_body = {"model": config.RERANKER_MODEL, "query": question, "documents": texts}

        for attempt in range(1, config.RERANKER_MAX_ATTEMPTS + 1):
            attempt_started = time.perf_counter()
            retry_after_header = None

            try:
                response = self.http_client.post(COHERE_RERANK_URL, headers=self.request_headers, json=request_body)
            except httpx.TransportError as error:  # timeout, no connection, ...
                failure = f"{type(error).__name__}: {error}"
            else:
                if response.status_code == 200:
                    return self.read_response(response.json(), len(texts), started, attempt_started)

                failure = f"HTTP {response.status_code}: {response.text[:300]}"
                retry_after_header = response.headers.get("Retry-After")

                if not is_temporary_failure(response.status_code):
                    raise RerankerError(f"Cohere refused the rerank request ({failure})")

            if attempt < config.RERANKER_MAX_ATTEMPTS:
                self.sleep(retry_wait_seconds(attempt, retry_after_header))

        raise RerankerError(f"Cohere rerank failed {config.RERANKER_MAX_ATTEMPTS} times; last problem: {failure}")

    # Turns Cohere's reply into a RerankResponse and notes tokens and timing in the trace.
    def read_response(
        self, response_body: dict[str, Any], text_count: int, started: float, attempt_started: float
    ) -> RerankResponse:
        billed_units = (response_body.get("meta") or {}).get("billed_units") or {}

        rerank_response = RerankResponse(
            relevance_scores=scores_in_sent_order(response_body, text_count),
            billed_input_tokens=int(billed_units.get("input_tokens") or 0),
            request_seconds=time.perf_counter() - attempt_started,
            retry_wait_seconds=attempt_started - started,
        )

        update_current_span(
            metadata={
                "model": config.RERANKER_MODEL,
                "candidates": text_count,
                "billed_input_tokens": rerank_response.billed_input_tokens,
                "request_seconds": round(rerank_response.request_seconds, 3),
                "retry_wait_seconds": round(rerank_response.retry_wait_seconds, 3),
            }
        )

        return rerank_response
