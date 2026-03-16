"""
BM25-like sparse encoder for hybrid search.

Tokenizes text, computes term-frequency weights, and maps tokens to integer
indices via a deterministic hash.  Qdrant stores these as sparse vectors and
(optionally) applies IDF at search time when the sparse vector config uses
``Modifier.IDF``.
"""

import hashlib
import math
import re
from collections import Counter

from custom_logger import get_logger_no_request

logger = get_logger_no_request(__name__)

VOCAB_SIZE = 2**16  # 65 536 hash buckets — trades rare collisions for compactness

_STOP_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall",
    "should", "may", "might", "can", "could", "must", "ought",
    "i", "me", "my", "we", "our", "you", "your", "he", "him", "his",
    "she", "her", "it", "its", "they", "them", "their",
    "this", "that", "these", "those", "what", "which", "who", "whom",
    "and", "but", "or", "nor", "not", "no", "so", "if", "then",
    "than", "too", "very", "just", "about", "above", "after", "again",
    "all", "also", "am", "any", "as", "at", "because", "before",
    "between", "both", "by", "each", "for", "from", "further",
    "get", "got", "here", "how", "in", "into", "more", "most",
    "of", "on", "once", "only", "other", "out", "over", "own",
    "same", "some", "still", "such", "to", "under", "until", "up",
    "when", "where", "while", "with",
})

_TOKEN_RE = re.compile(r"\w+")


def _hash_token(token: str) -> int:
    """Deterministic hash → integer index in [0, VOCAB_SIZE)."""
    return int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % VOCAB_SIZE


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower())
            if t not in _STOP_WORDS and len(t) > 1]


def build_sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """Return ``(indices, values)`` suitable for a Qdrant ``SparseVector``.

    Values are *log(1 + tf)* so high-frequency terms don't dominate.
    Hash collisions are accumulated (summed) which is safe for dot-product scoring.
    """
    tokens = tokenize(text)
    if not tokens:
        return [], []

    tf = Counter(tokens)
    sparse: dict[int, float] = {}
    for token, count in tf.items():
        idx = _hash_token(token)
        sparse[idx] = sparse.get(idx, 0.0) + math.log1p(count)

    indices = sorted(sparse.keys())
    values = [sparse[i] for i in indices]
    return indices, values
