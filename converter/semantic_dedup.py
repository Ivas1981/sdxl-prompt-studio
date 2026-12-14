"""Deterministic dependency-free text embeddings for slot/outfit dedup.

The old dedup used only `difflib.SequenceMatcher`, which is sensitive to word
order and short rephrasings. This module hashes word unigrams/bigrams and
character trigrams into a fixed-size vector (feature hashing), then compares
with cosine similarity. It is deterministic, fast and requires no model.
"""

import hashlib
import math
import re

_VECTOR_DIM = 256
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _bucket(feature: str, dims: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, "big")
    index = value % dims
    sign = 1.0 if (value >> 63) & 1 else -1.0
    return index, sign


def embed_text(text: str, dims: int = _VECTOR_DIM) -> list[float]:
    """Hash normalized word/char n-grams into an L2-normalized vector."""
    normalized = " ".join(_TOKEN_RE.findall((text or "").lower()))
    vector = [0.0] * dims
    if not normalized:
        return vector
    words = normalized.split()
    features: list[tuple[str, float]] = []
    features.extend((f"w:{word}", 2.0) for word in words)
    features.extend((f"b:{a}_{b}", 1.0) for a, b in zip(words, words[1:]))
    padded = f"^{normalized}$"
    features.extend(
        (f"c:{padded[i:i + 3]}", 0.35) for i in range(max(0, len(padded) - 2))
    )
    for feature, weight in features:
        index, sign = _bucket(feature, dims)
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    if norm > 0:
        vector = [value / norm for value in vector]
    return vector


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


def semantic_similarity(a: str, b: str, dims: int = _VECTOR_DIM) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return max(0.0, min(1.0, cosine_similarity(embed_text(a, dims), embed_text(b, dims))))
