"""Turns uploaded notes into searchable chunks and finds the ones relevant to a question.

Retrieval is BM25 (the ranking function behind most keyword search engines),
written out here instead of pulled from a library so every step is visible:

    score(q, chunk) = sum over query terms t of
        idf(t) * tf(t, chunk) * (k1 + 1) / (tf(t, chunk) + k1 * (1 - b + b * len(chunk) / avg_len))

Compared with counting shared words, BM25 down-weights common words ("the",
"process") through idf, stops a word repeated ten times from dominating (tf
saturates), and doesn't favour long chunks just because they contain more words.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS = set(
    "a an the is are was were be been of to in on for and or with as by at from this that "
    "these those it its into what which who how why when where do does did can could should "
    "would will explain define describe give list about".split()
)


@dataclass
class Chunk:
    text: str
    page: int  # 1-based page the chunk starts on


def _stem(word: str) -> str:
    # Just plurals, so "cells" matches "cell". A full stemmer mangles technical terms.
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS and len(t) > 1]


def load_pages(file_name: str, data: bytes) -> list[str]:
    if file_name.lower().endswith(".pdf"):
        import fitz  # PyMuPDF

        with fitz.open(stream=data, filetype="pdf") as pdf:
            return [page.get_text() for page in pdf]
    return [data.decode("utf-8", errors="ignore")]


def split_into_chunks(pages: list[str], max_chars: int = 900) -> list[Chunk]:
    """Packs whole sentences into chunks of at most max_chars, never across pages,
    so each chunk can be cited by page number."""
    chunks: list[Chunk] = []
    for page_no, text in enumerate(pages, start=1):
        sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
        current = ""
        for sentence in sentences:
            if current and len(current) + len(sentence) + 1 > max_chars:
                chunks.append(Chunk(current, page_no))
                current = ""
            current = f"{current} {sentence}".strip()
        if current:
            chunks.append(Chunk(current, page_no))
    return chunks


class BM25:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c.text)) for c in chunks]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(term for d in self.docs for term in d)
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score(self, query_terms: list[str], i: int) -> float:
        doc, length, total = self.docs[i], self.lengths[i], 0.0
        for t in query_terms:
            tf = doc.get(t, 0)
            if tf:
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                total += self.idf[t] * tf * (self.k1 + 1) / norm
        return total

    def search(self, query: str, top_k: int = 4) -> list[tuple[Chunk, float]]:
        terms = tokenize(query)
        scored = [(self.chunks[i], self.score(terms, i)) for i in range(len(self.chunks))]
        scored = [s for s in scored if s[1] > 0]
        scored.sort(key=lambda s: s[1], reverse=True)
        return scored[:top_k]


def format_context(hits: list[tuple[Chunk, float]]) -> str:
    return "\n\n".join(f"[page {c.page}] {c.text}" for c, _ in hits)


def spread_sample(chunks: list[Chunk], max_chars: int = 12000) -> str:
    """Evenly spaced chunks from the whole document, for tasks with no query
    (flashcards, quiz on everything) so they don't only cover the first pages."""
    if not chunks:
        return ""
    per_chunk = max(sum(len(c.text) for c in chunks) // len(chunks), 1)
    want = max(1, min(len(chunks), max_chars // per_chunk))
    step = len(chunks) / want
    picked = [chunks[int(i * step)] for i in range(want)]
    return "\n\n".join(f"[page {c.page}] {c.text}" for c in picked)
