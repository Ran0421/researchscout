"""Retrieval systems behind one interface: BM25, dense, hybrid (RRF), and cross-encoder re-rank.

Every system exposes `search(query, k) -> list[(paper_id, score)]`, best first.
Heavy dependencies (sentence-transformers) are imported lazily so BM25 and the
metrics work without them.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np

from .schema import Paper

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was we with our "
    "can not which their these those into than then also such using use used based via over under between".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def doc_text(p: Paper) -> str:
    return f"{p.title}. {p.abstract}"


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, papers: Sequence[Paper]):
        from rank_bm25 import BM25Okapi

        self.ids = [p.paper_id for p in papers]
        self._bm25 = BM25Okapi([tokenize(doc_text(p)) for p in papers])

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        scores = self._bm25.get_scores(tokenize(query))
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


class DenseRetriever:
    """Sentence-embedding retriever. Corpus embeddings are cached to disk as .npy."""

    name = "dense"

    def __init__(
        self,
        papers: Sequence[Paper],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: str | Path = "data/processed/emb_cache",
        query_prefix: str = "",
    ):
        from sentence_transformers import SentenceTransformer

        self.ids = [p.paper_id for p in papers]
        self.query_prefix = query_prefix
        self.model = SentenceTransformer(model_name)
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^A-Za-z0-9]+", "_", model_name)
        # cache key includes ids so a changed corpus never reuses stale vectors
        corpus_hash = hashlib.sha1("\n".join(doc_text(p) for p in papers).encode()).hexdigest()[:12]
        key = f"{safe}_{corpus_hash}.npy"
        f = cache / key
        if f.exists():
            self.emb = np.load(f)
        else:
            self.emb = self.model.encode(
                [doc_text(p) for p in papers], batch_size=32, normalize_embeddings=True, show_progress_bar=True
            )
            np.save(f, self.emb)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        q = self.model.encode([self.query_prefix + query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores, kind="stable")[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


def rrf_fuse(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion (Cormack et al. 2009): score = sum 1/(k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, pid in enumerate(ranking, start=1):
            scores[pid] = scores.get(pid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class HybridRRF:
    name = "hybrid_rrf"

    def __init__(self, parts: Sequence[Retriever], depth: int = 100, rrf_k: int = 60):
        self.parts, self.depth, self.rrf_k = parts, depth, rrf_k

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        rankings = [[pid for pid, _ in r.search(query, self.depth)] for r in self.parts]
        return rrf_fuse(rankings, self.rrf_k)[:k]


class CrossEncoderReranker:
    """Re-scores the top-`depth` candidates of a first-stage retriever with a cross-encoder."""

    def __init__(
        self,
        first_stage: Retriever,
        papers: Sequence[Paper],
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        depth: int = 50,
    ):
        from sentence_transformers import CrossEncoder

        self.first = first_stage
        self.depth = depth
        self.name = f"{first_stage.name}+ce"
        self.ce = CrossEncoder(model_name)
        self.text = {p.paper_id: doc_text(p) for p in papers}

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        cands = [pid for pid, _ in self.first.search(query, self.depth)]
        scores = self.ce.predict([(query, self.text[pid]) for pid in cands])
        order = np.argsort(-np.asarray(scores), kind="stable")[:k]
        return [(cands[i], float(scores[i])) for i in order]
