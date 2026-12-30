# ---------------------------------------------------------
# config.py
#
# Central settings for the RAG system: data locations, model names,
# the Chroma collection name, LLM prices and evaluation paths.
#
# Every value has a local default and can be overridden with an
# environment variable (e.g. in .env, or on a server when deployed),
# so no path or key is hard-coded in the rest of the code.
# Secrets such as OPENAI_API_KEY are never stored here; they are
# read from the environment by the libraries that need them.
# ---------------------------------------------------------

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Repository root: src/rag/config.py -> parents[2]
REPO_DIR = Path(__file__).resolve().parents[2]

# Load .env from the repository root (git-ignored). Variables that are
# already set in the environment take precedence.
load_dotenv(REPO_DIR / ".env")


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name, default)).expanduser()


# ---------------------------------------------------------
# Data locations (outside the repository)
# ---------------------------------------------------------

DATA_DIR = _path("RAG_DATA_DIR", Path.home() / "Projects" / "ionos-docs")

CHUNKS_FILE = _path("RAG_CHUNKS_FILE", DATA_DIR / "processed" / "chunks.jsonl")
CHROMA_DIR = _path("RAG_CHROMA_DIR", DATA_DIR / "chroma")
EMBEDDING_CACHE_DIR = _path("RAG_EMBEDDING_CACHE_DIR", DATA_DIR / "embedding_cache")


# ---------------------------------------------------------
# Index and models
# ---------------------------------------------------------

COLLECTION_NAME = os.environ.get("RAG_COLLECTION_NAME", "ionos_docs")
EMBEDDING_MODEL = os.environ.get("RAG_EMBEDDING_MODEL", "text-embedding-3-small")


# ---------------------------------------------------------
# Retrieval
# ---------------------------------------------------------

# Which retrieval method to use by default: "vector", "bm25",
# "hybrid" or "hybrid_rerank" (needs COHERE_API_KEY). See
# rag/retrieval.py.
RETRIEVAL_MODE = os.environ.get("RAG_RETRIEVAL_MODE", "vector")

# How many chunks to retrieve per question.
TOP_K = int(os.environ.get("RAG_TOP_K", "5"))

# Hybrid search: how many chunks vector search and BM25 each fetch
# before the two lists are merged (the candidate pool), and the
# constant in the Reciprocal Rank Fusion formula 1 / (constant + rank).
# 60 is the standard value from the paper that introduced RRF.
HYBRID_CANDIDATES_PER_METHOD = int(os.environ.get("RAG_HYBRID_CANDIDATES_PER_METHOD", "20"))
RRF_CONSTANT = int(os.environ.get("RAG_RRF_CONSTANT", "60"))

# Reranking ("hybrid_rerank"): the Cohere model that scores all merged
# hybrid candidates (20-40 chunks), how long to wait for one reply, and
# how often to try when Cohere is busy or its rate limit is reached.
# "rerank-v5.0-fast" is the quicker, cheaper alternative.
RERANKER_MODEL = os.environ.get("RAG_RERANKER_MODEL", "rerank-v5.0-pro")
RERANKER_TIMEOUT_SECONDS = float(os.environ.get("RAG_RERANKER_TIMEOUT_SECONDS", "30"))
RERANKER_MAX_ATTEMPTS = int(os.environ.get("RAG_RERANKER_MAX_ATTEMPTS", "6"))

# Cohere prices in USD per 1 million input tokens (as of 2026-12-28;
# https://cohere.com/blog/rerank-5). Models missing here get no cost
# estimate.
RERANKER_PRICES_USD_PER_1M_TOKENS = {
    "rerank-v5.0-pro": 0.05,
    "rerank-v5.0-fast": 0.02,
}


# ---------------------------------------------------------
# Generation
# ---------------------------------------------------------

LLM_MODEL = os.environ.get("RAG_LLM_MODEL", "gpt-5.4-mini")
LLM_TEMPERATURE = float(os.environ.get("RAG_LLM_TEMPERATURE", "0"))

# Versioned prompts live in the repository (configs/prompts.yaml).
PROMPTS_FILE = _path("RAG_PROMPTS_FILE", REPO_DIR / "configs" / "prompts.yaml")
PROMPT_VERSION = os.environ.get("RAG_PROMPT_VERSION", "v1")

# OpenAI prices in USD per 1 million tokens, used to estimate the cost
# of each answer (prices as of 2026-10-07; check
# https://developers.openai.com/api/docs/pricing when they change).
# Models missing here get no cost estimate.
LLM_PRICES_USD_PER_1M_TOKENS = {
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.075, "output": 4.50},
    "gpt-5.4": {"input": 2.50, "cached_input": 0.25, "output": 15.00},
    # Anthropic prices (as of 2026-10-09; https://platform.claude.com/docs
    # pricing). Claude Sonnet 5 is the server-side fallback for the judge.
    "claude-sonnet-5-5": {"input": 2.00, "cached_input": 0.20, "output": 10.00},
    "claude-sonnet-5": {"input": 2.00, "cached_input": 0.20, "output": 10.00},
}


# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------

# The golden evaluation set (in the repository) and the folder where
# each evaluation run writes its results.
GOLDEN_SET_FILE = _path("RAG_GOLDEN_SET_FILE", REPO_DIR / "eval" / "golden_set.jsonl")
EVAL_RESULTS_DIR = _path("RAG_EVAL_RESULTS_DIR", REPO_DIR / "eval" / "results")

# The LLM that grades answers in scripts/score_eval.py (RAGAS judge): a
# stronger model than the one that writes the answers (LLM_MODEL), from
# a different provider, so the judge does not favour its own model
# family. Claude needs ANTHROPIC_API_KEY in .env. The effort level
# (Claude only) keeps its thinking short for simple grading decisions.
EVAL_JUDGE_MODEL = os.environ.get("RAG_EVAL_JUDGE_MODEL", "claude-sonnet-5-5")
EVAL_JUDGE_EFFORT = os.environ.get("RAG_EVAL_JUDGE_EFFORT", "low")


# ---------------------------------------------------------
# API
# ---------------------------------------------------------

# Browser origins allowed to call the API (comma separated), e.g. the
# local React dev server and later the Vercel domain.
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("RAG_CORS_ORIGINS", "http://localhost:5180").split(",")
    if origin.strip()
]
