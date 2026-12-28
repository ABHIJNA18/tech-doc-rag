# ---------------------------------------------------------
# keyword_tokenizer.py
#
# Cuts text into the words that keyword search (BM25) matches on.
# The same function is used for the chunks (when the keyword index is
# built) and for the question (when searching), so both sides are cut
# the same way.
#
# Rules, chosen for technical docs full of identifiers:
#   - lower-case everything ("Error" and "error" are the same word)
#   - thousands separators are removed ("65,535" -> "65535")
#   - identifiers joined by "_", "-" or "." are kept whole AND split
#     into their parts, so a question can match the exact identifier
#     or a single part of it:
#       RATE_LIMIT_EXCEEDED -> rate_limit_exceeded, rate, limit, exceeded
#   - everything else that is not a letter or digit separates words
#     ("/snapshots/{snapshotId}/restores" -> snapshots, snapshotid, restores)
#   - very common English words ("the", "what", "is") are dropped; they
#     appear in almost every chunk and would only add noise
#
# No stemming ("sizes" and "size" stay different words), to keep the
# matching exact and easy to explain.
# ---------------------------------------------------------

from __future__ import annotations

import re

# A word: letters/digits, optionally joined to more letters/digits by
# "_", "-" or ".". The joiner must have a letter or digit on both sides,
# so "error." at the end of a sentence is just "error".
COMPOUND_WORD_RE = re.compile(r"[a-z0-9]+(?:[_.\-][a-z0-9]+)*")
WORD_PART_SEPARATOR_RE = re.compile(r"[_.\-]")
THOUSANDS_SEPARATOR_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")

STOP_WORDS = frozenset(
    """
    a an and are as at be been but by can could did do does for from had has have how i if in into is it
    its me my of on or our so than that the their them then there these they this to was we were what
    when where which who why will with would you your
    """.split()
)


# Cuts a text into lower-case keyword-search words, keeping identifiers whole and adding their parts.
def tokenize_for_keyword_search(text: str) -> list[str]:
    text = THOUSANDS_SEPARATOR_RE.sub("", text.lower())
    tokens: list[str] = []

    for compound_word in COMPOUND_WORD_RE.findall(text):
        word_parts = WORD_PART_SEPARATOR_RE.split(compound_word)
        candidates = [compound_word, *word_parts] if len(word_parts) > 1 else [compound_word]
        tokens.extend(token for token in candidates if token not in STOP_WORDS)

    return tokens
