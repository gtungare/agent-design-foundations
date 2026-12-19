"""A deterministic stand-in for an embedding model.

Hashes word stems into a fixed-size vector so retrieval runs offline and the
tests are repeatable. Swap `embed` for a real embedding model in production;
nothing else in the package changes.
"""
import hashlib
import math
import re

DIM = 2048
STOPWORDS = {"the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "we", "our", "is",
             "are", "was", "were", "did", "do", "what", "which", "why", "how", "it", "that",
             "this", "with", "be", "as", "at", "by", "from", "about", "us", "you", "i"}


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:6] for w in words if w not in STOPWORDS]   # crude stemming: first 6 letters


def embed(text: str) -> list[float]:
    vec = [0.0] * DIM
    for tok in tokens(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % DIM] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
