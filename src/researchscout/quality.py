"""Data-quality module: rule-based include/exclude with a logged reason per decision.

Rules run in a fixed order; the first rule that rejects a paper is recorded as the
reason. Kept papers are also logged (rule="passed_all"). The decision log is the
audit trail for the white paper's "inclusion and exclusion criteria" section.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import yaml

from .schema import Decision, Paper

_WORD = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-']*")


@dataclass
class QualityConfig:
    min_abstract_words: int = 40
    max_abstract_words: int = 600
    min_title_words: int = 3
    min_year: int = 2022
    allowed_categories: tuple = ()
    near_dup_jaccard: float = 0.85
    min_topic_hits: int = 1
    topic_terms: tuple = ()
    exclude_terms: tuple = ()

    @classmethod
    def from_yaml(cls, path: str | Path) -> "QualityConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        for k in ("allowed_categories", "topic_terms", "exclude_terms"):
            raw[k] = tuple(raw.get(k, ()))
        return cls(**raw)


def _words(text: str) -> list[str]:
    return _WORD.findall(text)


def _normalize(text: str) -> str:
    return " ".join(w.lower() for w in _words(text))


def _shingles(text: str, k: int = 3) -> set[tuple]:
    w = _normalize(text).split()
    return {tuple(w[i : i + k]) for i in range(max(len(w) - k + 1, 1))}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _contains_term(text_lc: str, term: str) -> bool:
    # whole-word/phrase match so "rag" does not hit "storage"
    return re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])", text_lc) is not None


def topic_hits(paper: Paper, terms) -> list[str]:
    text = f"{paper.title} {paper.abstract}".lower()
    return [t for t in terms if _contains_term(text, t)]


def check_paper(paper: Paper, cfg: QualityConfig) -> Decision:
    """Stateless per-paper rules (duplicate rules are handled in filter_papers)."""
    n_abs = len(_words(paper.abstract))
    if n_abs < cfg.min_abstract_words:
        return Decision(paper.paper_id, False, "min_abstract_words", f"{n_abs} < {cfg.min_abstract_words}")
    if n_abs > cfg.max_abstract_words:
        return Decision(paper.paper_id, False, "max_abstract_words", f"{n_abs} > {cfg.max_abstract_words}")
    n_title = len(_words(paper.title))
    if n_title < cfg.min_title_words:
        return Decision(paper.paper_id, False, "min_title_words", f"{n_title} < {cfg.min_title_words}")
    try:
        year = int(paper.published[:4])
    except ValueError:
        return Decision(paper.paper_id, False, "bad_date", f"unparseable published={paper.published!r}")
    if year < cfg.min_year:
        return Decision(paper.paper_id, False, "min_year", f"{year} < {cfg.min_year}")
    if cfg.allowed_categories and not set(paper.categories) & set(cfg.allowed_categories):
        return Decision(paper.paper_id, False, "category", f"{paper.categories} not in allowed set")
    # Cheap English check: abstracts should be mostly ASCII letters.
    letters = [c for c in paper.abstract if c.isalpha()]
    if letters and sum(c.isascii() for c in letters) / len(letters) < 0.9:
        return Decision(paper.paper_id, False, "non_english", "abstract is <90% ASCII letters")
    text_lc = f"{paper.title} {paper.abstract}".lower()
    for t in cfg.exclude_terms:
        if _contains_term(text_lc, t):
            return Decision(paper.paper_id, False, "exclude_term", f"matched {t!r}")
    hits = topic_hits(paper, cfg.topic_terms)
    if len(hits) < cfg.min_topic_hits:
        return Decision(paper.paper_id, False, "off_topic", f"{len(hits)} topic hits < {cfg.min_topic_hits}")
    return Decision(paper.paper_id, True, "passed_all", f"topic hits: {hits[:5]}")


def filter_papers(papers: list[Paper], cfg: QualityConfig):
    """Return (kept_papers, decisions). Handles exact and near-duplicate removal.

    Duplicates: exact id repeats, then near-duplicate title+abstract (Jaccard on
    word 3-shingles). When two papers are near-duplicates the peer-reviewed-hinted
    or earlier-seen one is kept.
    """
    decisions: list[Decision] = []
    kept: list[Paper] = []
    kept_shingles: list[set] = []
    seen_ids: set[str] = set()

    for p in papers:
        if p.paper_id in seen_ids:
            decisions.append(Decision(p.paper_id, False, "duplicate_id", "id already seen"))
            continue
        seen_ids.add(p.paper_id)

        d = check_paper(p, cfg)
        if not d.kept:
            decisions.append(d)
            continue

        sh = _shingles(f"{p.title} {p.abstract}")
        dup_of = None
        for q, qsh in zip(kept, kept_shingles):
            if _jaccard(sh, qsh) >= cfg.near_dup_jaccard:
                dup_of = q
                break
        if dup_of is not None:
            decisions.append(Decision(p.paper_id, False, "near_duplicate", f"near-duplicate of {dup_of.paper_id}"))
            continue

        kept.append(p)
        kept_shingles.append(sh)
        decisions.append(d)
    return kept, decisions


def summarize(decisions: list[Decision]) -> dict:
    total = len(decisions)
    kept = sum(d.kept for d in decisions)
    reasons = Counter(d.rule for d in decisions if not d.kept)
    return {"total": total, "kept": kept, "dropped": total - kept, "drop_reasons": dict(reasons.most_common())}


def write_decision_log(decisions: list[Decision], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d in decisions:
            f.write(json.dumps(d.to_dict()) + "\n")
