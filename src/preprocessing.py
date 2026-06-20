from __future__ import annotations

import re
from functools import lru_cache


TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-]+")
FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "was",
    "were", "with", "we", "our", "using", "use", "used", "into", "their",
}


@lru_cache(maxsize=1)
def english_stopwords() -> set[str]:
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except (ImportError, LookupError):
        return set(FALLBACK_STOPWORDS)


def tokenize(text: str) -> list[str]:
    stopwords = english_stopwords()
    tokens = TOKEN_RE.findall(text.lower())
    return [token for token in tokens if len(token) > 2 and token not in stopwords]


def normalize_dense_text(text: str) -> str:
    return " ".join(text.split())

