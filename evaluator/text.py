"""Deterministic text utilities: tokenizer, n-grams, phrase matching.

Everything here is pure and seedless so retrieval and grounding produce
byte-identical output across runs. The tokenizer is intentionally simple and
documented rather than relying on an external NLP model (which would add
nondeterminism and a heavy dependency).
"""
from __future__ import annotations

import re
import unicodedata

# Small, explicit English stopword set. Kept short on purpose: for a tiny policy
# KB, aggressive stopword removal hurts more than it helps.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "to",
    "of", "in", "on", "for", "and", "or", "but", "if", "then", "as", "at", "by",
    "with", "from", "your", "you", "i", "we", "they", "he", "she", "it", "its",
    "this", "that", "these", "those", "do", "does", "did", "my", "me", "our",
    "us", "their", "them", "what", "how", "when", "where", "who", "which", "s", "t",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """NFKC-normalise and lowercase."""
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Split into lowercase alphanumeric tokens, dropping stopwords by default."""
    toks = _TOKEN_RE.findall(normalize(text))
    if keep_stopwords:
        return toks
    return [t for t in toks if t not in STOPWORDS]


def bigrams(tokens: list[str]) -> list[tuple[str, str]]:
    return list(zip(tokens, tokens[1:]))


def normalized_phrase(s: str) -> str:
    """Collapse a phrase to space-joined alphanumeric tokens for robust matching."""
    return " ".join(_TOKEN_RE.findall(normalize(s)))


def phrase_present(haystack: str, needle: str) -> bool:
    """True if `needle` appears in `haystack` after normalisation.

    Matches on token-joined strings so punctuation/whitespace differences don't
    cause misses (e.g. "24 hours" matches "...within 24 hours.").
    """
    n = normalized_phrase(needle)
    if not n:
        return False
    h = normalized_phrase(haystack)
    return n in h


def longest_common_run(a: list[str], b: list[str]) -> int:
    """Longest contiguous shared token run (verbatim-quote length) via DP."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    best = 0
    for i in range(1, len(a) + 1):
        cur = [0] * (len(b) + 1)
        ai = a[i - 1]
        for j in range(1, len(b) + 1):
            if ai == b[j - 1]:
                cur[j] = prev[j - 1] + 1
                if cur[j] > best:
                    best = cur[j]
        prev = cur
    return best
