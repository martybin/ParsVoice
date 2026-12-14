"""Exact and near-duplicate detection.

Character shingles of width ``n`` turn a string into a set. Jaccard similarity is

    J(A, B) = |A ∩ B| / |A ∪ B|

Exact duplicates are the special case ``J = 1`` after normalization, and they
are removed with a set lookup. Near duplicates use the same score. Comparing
every pair is ``O(N^2)`` set operations, which is acceptable for the small
subsets this phase prepares.

MinHash estimates Jaccard from ``k`` independent minimum hashes:

    J_hat = (1 / k) * count(min_i(A) == min_i(B))

Identical sets estimate 1 and disjoint sets estimate 0. The hashes are
SHA-256, so the estimate does not depend on Python's randomized ``hash``.
"""

from __future__ import annotations

import hashlib


def character_shingles(text: str, n: int = 3) -> frozenset[str]:
    """Return the set of character n-grams, ignoring whitespace."""
    if n < 1:
        raise ValueError("n must be positive.")
    compact = "".join(text.split())
    if len(compact) <= n:
        return frozenset({compact}) if compact else frozenset()
    return frozenset(compact[index : index + n] for index in range(len(compact) - n + 1))


def jaccard_similarity(left: frozenset[str], right: frozenset[str]) -> float:
    """Return the Jaccard similarity of two shingle sets."""
    if not left and not right:
        return 1.0
    union = left | right
    if not union:
        return 1.0
    return len(left & right) / len(union)


def minhash_signature(shingles: frozenset[str], num_hashes: int = 32) -> tuple[int, ...]:
    """Return the MinHash signature of a shingle set."""
    if num_hashes < 1:
        raise ValueError("num_hashes must be positive.")
    if not shingles:
        return tuple((1 << 64) - 1 for _ in range(num_hashes))
    signature: list[int] = []
    for index in range(num_hashes):
        smallest = min(_hash_token(index, shingle) for shingle in shingles)
        signature.append(smallest)
    return tuple(signature)


def estimated_jaccard(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    """Estimate Jaccard similarity from two MinHash signatures."""
    if len(left) != len(right) or not left:
        raise ValueError("Signatures must be non-empty and the same length.")
    matches = sum(item == other for item, other in zip(left, right, strict=True))
    return matches / len(left)


def kept_indices(texts: list[str], *, threshold: float, n: int = 3) -> list[int]:
    """Return indices to keep after exact and near-duplicate removal.

    The first copy wins, so the result depends on input order and not on set
    iteration order.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")
    kept: list[int] = []
    exact: set[str] = set()
    stored: list[frozenset[str]] = []
    for index, text in enumerate(texts):
        if text in exact:
            continue
        shingles = character_shingles(text, n)
        if any(jaccard_similarity(shingles, previous) >= threshold for previous in stored):
            continue
        exact.add(text)
        stored.append(shingles)
        kept.append(index)
    return kept


def _hash_token(index: int, shingle: str) -> int:
    digest = hashlib.sha256(f"{index}\0{shingle}".encode()).digest()
    return int.from_bytes(digest[:8], "big")
