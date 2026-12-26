"""Core data model shared by ingestion, quality filtering and retrieval."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Paper:
    paper_id: str                      # e.g. arXiv id without version: 2401.01234
    title: str
    abstract: str
    authors: list[str] = field(default_factory=list)
    published: str = ""                # ISO date, YYYY-MM-DD
    categories: list[str] = field(default_factory=list)
    journal_ref: Optional[str] = None  # present => likely peer-reviewed venue
    doi: Optional[str] = None
    source: str = "arxiv"
    url: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Paper":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**known)

    @property
    def peer_reviewed_hint(self) -> bool:
        """Weak signal only: arXiv journal_ref/DOI means a venue claimed it."""
        return bool(self.journal_ref or self.doi)


@dataclass
class Decision:
    """One include/exclude decision with a machine-readable reason."""
    paper_id: str
    kept: bool
    rule: str          # rule name, e.g. "min_abstract_words"
    detail: str = ""   # human-readable explanation

    def to_dict(self) -> dict:
        return asdict(self)
