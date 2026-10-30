# ---------------------------------------------------------
# test_keyword_tokenizer.py
#
# Checks that the keyword-search tokenizer cuts technical text the way
# BM25 needs it: identifiers kept whole and split into their parts,
# numbers joined, punctuation and common words dropped. Examples are
# taken from real golden-set questions and doc chunks.
#
# Run (from the repository root, no API calls):
#   .venv/bin/python -m unittest discover -s tests -v
# ---------------------------------------------------------

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rag.keyword_tokenizer import tokenize_for_keyword_search  # noqa: E402


class KeywordTokenizerTests(unittest.TestCase):
    # Error codes with underscores stay whole, and their parts are added.
    def test_underscore_identifier_is_kept_whole_and_split(self):
        self.assertEqual(
            tokenize_for_keyword_search("429 - RATE_LIMIT_EXCEEDED"),
            ["429", "rate_limit_exceeded", "rate", "limit", "exceeded"],
        )

    # Environment variables: the "=" separates the name from the value.
    def test_environment_variable(self):
        self.assertEqual(
            tokenize_for_keyword_search("IONOS_MCP_EAGER_LOAD=true"),
            ["ionos_mcp_eager_load", "ionos", "mcp", "eager", "load", "true"],
        )

    # Image sizes such as 1792x1024 are one word; quotes are dropped.
    def test_image_size_is_one_word(self):
        self.assertEqual(tokenize_for_keyword_search('"1792x1024"'), ["1792x1024"])

    # "65,535" in the docs must match "65535" (and the other way round).
    def test_thousands_separator_is_removed(self):
        self.assertEqual(tokenize_for_keyword_search("65,535 bytes"), ["65535", "bytes"])

    # API paths: slashes and braces separate words; capitals become lower-case.
    def test_api_path(self):
        self.assertEqual(
            tokenize_for_keyword_search("/snapshots/{snapshotId}/restores"),
            ["snapshots", "snapshotid", "restores"],
        )

    # Hyphenated header names stay whole, and their parts are added.
    def test_hyphenated_identifier(self):
        self.assertEqual(
            tokenize_for_keyword_search("X-RateLimit-Remaining-Requests"),
            ["x-ratelimit-remaining-requests", "x", "ratelimit", "remaining", "requests"],
        )

    # A full stop at the end of a sentence is not part of the word.
    def test_sentence_full_stop_is_not_a_joiner(self):
        self.assertEqual(tokenize_for_keyword_search("error. Next"), ["error", "next"])

    # Question words and other very common words are dropped.
    def test_common_words_are_dropped(self):
        self.assertEqual(
            tokenize_for_keyword_search("What does a 429 error mean in the AI Model Hub?"),
            ["429", "error", "mean", "ai", "model", "hub"],
        )

    # Empty text gives no words.
    def test_empty_text(self):
        self.assertEqual(tokenize_for_keyword_search(""), [])


if __name__ == "__main__":
    unittest.main()
