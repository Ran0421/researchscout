"""Extractive tech-transfer brief + faithfulness check.

The brief is built only from sentences copied out of retrieved abstracts, each tagged
with its arXiv id. `check_faithfulness` verifies any list of (claim, paper_id) pairs
against the source abstracts, so it also works on a brief written by an LLM later.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
_WORD = re.compile(r"[a-z0-9][a-z0-9\-\.]*")
_NUM = re.compile(r"\d+(?:\.\d+)?")
_STOP = set("a an the of and or to in on for with by is are was were be this that these those as at from it its we our their".split())
_CONTRIB = re.compile(r"\b(we (propose|present|introduce|develop|study|show|find|release)|this (paper|work) (presents|proposes|introduces|studies))\b", re.I)
_FINDING = re.compile(r"\b(show|shows|find|finds|found|demonstrate|demonstrates|indicate|indicates|reveal|reveals)\b|does not|do not", re.I)
_GENERIC = set("rag retrieval retrieval-augmented augmented generation systems system pipelines pipeline models model quality improve".split())
_RESULT = re.compile(r"\b(outperform|achiev|improv|reduc|increase|lower|higher|better|gain|surpass|match)\w*\b", re.I)


def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    return [s.strip() for s in _SENT.split(text) if len(s.split()) >= 5]


def _content(s: str) -> set[str]:
    return {w for w in _WORD.findall(s.lower()) if w not in _STOP and len(w) > 2}


def _overlap(query_words: set[str], sent: str) -> float:
    cw = _content(sent)
    return len(query_words & cw) / (len(query_words) or 1)


@dataclass
class Claim:
    section: str   # contribution | evidence | relevance
    text: str
    paper_id: str


def extract_claims(paper, query: str) -> list[Claim]:
    """Up to three verbatim sentences. A section is omitted rather than filled with weak text.

    contribution: a "we propose/present..." (or finding-style) sentence, never a question
    evidence    : a sentence with a number and a result verb, never a question
    relevance   : needs overlap with the query's distinctive (non-generic) words
    """
    sents = split_sentences(paper.abstract)
    if not sents:
        return []
    qw = _content(query)
    qd = (qw - _GENERIC) or qw
    used: set[int] = set()
    out: list[Claim] = []

    def pick(section, score, ok):
        cands = [i for i in range(len(sents)) if i not in used and not sents[i].rstrip().endswith("?") and ok(sents[i])]
        if cands:
            best = max(cands, key=lambda i: score(sents[i]))
            used.add(best)
            out.append(Claim(section, sents[best], paper.paper_id))

    pick("contribution", lambda s: (2 if _CONTRIB.search(s) else 1) + _overlap(qd, s),
         lambda s: bool(_CONTRIB.search(s) or _FINDING.search(s)))
    pick("evidence", lambda s: (1 if _RESULT.search(s) else 0) + 0.5 * _overlap(qd, s),
         lambda s: bool(_NUM.search(s) and _RESULT.search(s)))
    pick("relevance", lambda s: _overlap(qd, s), lambda s: _overlap(qd, s) >= 0.25)
    return out


def build_brief(query: str, ranked, by_id, k: int = 5) -> tuple[str, list[Claim]]:
    """ranked: [(paper_id, score)] best first. Returns (markdown, claims)."""
    claims: list[Claim] = []
    lines = [f"# Research brief: {query}", "",
             "_Extractive: every sentence below is copied verbatim from the cited abstract. "
             "No claim is generated._", ""]
    for rank, (pid, _) in enumerate(ranked[:k], 1):
        p = by_id[pid]
        cs = extract_claims(p, query)
        claims.extend(cs)
        lines.append(f"## {rank}. {p.title}")
        lines.append(f"arXiv:{pid} · {p.published[:10]} · {p.url}")
        lines.append("")
        for c in cs:
            lines.append(f"- **{c.section.capitalize()}:** {c.text} [arXiv:{pid}]")
        lines.append("")
    return "\n".join(lines), claims


def _norm(s: str) -> str:
    return " ".join(s.lower().split())


def check_faithfulness(claims, by_id, min_support: float = 0.7) -> list[dict]:
    """Verify each claim against its cited abstract.

    verbatim   : claim text appears in the abstract (normalised whitespace/case)
    support    : fraction of the claim's content words found in the best-matching abstract sentence
    numbers_ok : every number in the claim also occurs in the abstract
    A claim passes if verbatim, or (support >= min_support and numbers_ok).
    """
    results = []
    for c in claims:
        p = by_id.get(c.paper_id)
        if p is None:
            results.append({"paper_id": c.paper_id, "claim": c.text, "verbatim": False,
                            "support": 0.0, "numbers_ok": False, "passed": False, "reason": "unknown paper id"})
            continue
        abstract = p.abstract
        verbatim = _norm(c.text) in _norm(abstract)
        cw = _content(c.text)
        support = max((len(cw & _content(s)) / (len(cw) or 1) for s in split_sentences(abstract)), default=0.0)
        abs_nums = set(_NUM.findall(abstract))
        numbers_ok = all(n in abs_nums for n in _NUM.findall(c.text))
        passed = verbatim or (support >= min_support and numbers_ok)
        reason = "" if passed else ("number not in source" if not numbers_ok else "low lexical support")
        results.append({"paper_id": c.paper_id, "claim": c.text, "verbatim": verbatim,
                        "support": round(support, 3), "numbers_ok": numbers_ok, "passed": passed, "reason": reason})
    return results


def faithfulness_summary(results) -> str:
    n = len(results)
    ok = sum(r["passed"] for r in results)
    verb = sum(r["verbatim"] for r in results)
    return f"Faithfulness: {ok}/{n} claims supported ({verb} verbatim)."
