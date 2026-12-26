"""Ingestion: arXiv Atom API client (cached, polite) and JSONL helpers."""
from __future__ import annotations

import hashlib
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Iterator
from urllib.parse import urlencode

from .schema import Paper

ARXIV_API = "http://export.arxiv.org/api/query"
NS = {
    "a": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
}
# arXiv asks for <= 1 request per 3 seconds.
MIN_INTERVAL_S = 3.0


def _text(el, path: str) -> str:
    node = el.find(path, NS)
    return " ".join((node.text or "").split()) if node is not None else ""


def _strip_version(arxiv_url: str) -> str:
    pid = arxiv_url.rsplit("/abs/", 1)[-1]
    return pid.rsplit("v", 1)[0] if "v" in pid and pid.rsplit("v", 1)[1].isdigit() else pid


def parse_atom(xml_text: str) -> list[Paper]:
    """Parse an arXiv Atom feed into Paper objects."""
    root = ET.fromstring(xml_text)
    papers: list[Paper] = []
    for entry in root.findall("a:entry", NS):
        id_url = _text(entry, "a:id")
        if not id_url:
            continue
        pub = _text(entry, "a:published")[:10]
        papers.append(
            Paper(
                paper_id=_strip_version(id_url),
                title=_text(entry, "a:title"),
                abstract=_text(entry, "a:summary"),
                authors=[_text(a, "a:name") for a in entry.findall("a:author", NS)],
                published=pub,
                categories=[c.get("term", "") for c in entry.findall("a:category", NS)],
                journal_ref=_text(entry, "arxiv:journal_ref") or None,
                doi=_text(entry, "arxiv:doi") or None,
                source="arxiv",
                url=id_url,
            )
        )
    return papers


class ArxivClient:
    """Minimal cached arXiv client. Responses are cached on disk by query hash."""

    def __init__(self, cache_dir: str | Path = "data/raw/cache", session=None):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_call = 0.0
        if session is None:
            import requests  # lazy import keeps offline tests dependency-free

            session = requests.Session()
        self.session = session

    def _fetch(self, params: dict) -> str:
        key = hashlib.sha1(urlencode(sorted(params.items())).encode()).hexdigest()
        cache_file = self.cache_dir / f"{key}.xml"
        if cache_file.exists():
            return cache_file.read_text(encoding="utf-8")
        wait = MIN_INTERVAL_S - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        resp = self.session.get(
            ARXIV_API,
            params=params,
            timeout=60,
            headers={"User-Agent": "ResearchScout/0.1 (research project)"},
        )
        resp.raise_for_status()
        self._last_call = time.time()
        cache_file.write_text(resp.text, encoding="utf-8")
        return resp.text

    def search(self, query: str, max_results: int = 100, page_size: int = 100) -> Iterator[Paper]:
        """Yield papers for an arXiv search_query, newest first."""
        fetched = 0
        while fetched < max_results:
            n = min(page_size, max_results - fetched)
            xml_text = self._fetch(
                {
                    "search_query": query,
                    "start": fetched,
                    "max_results": n,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                }
            )
            batch = parse_atom(xml_text)
            if not batch:
                return
            yield from batch
            fetched += len(batch)


def build_query(terms: Iterable[str], categories: Iterable[str]) -> str:
    """e.g. (abs:"retrieval augmented generation" OR ...) AND (cat:cs.CL OR cat:cs.IR)"""
    t = " OR ".join(f'abs:"{x}"' for x in terms)
    c = " OR ".join(f"cat:{x}" for x in categories)
    return f"({t}) AND ({c})"


def write_jsonl(papers: Iterable[Paper], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: str | Path) -> list[Paper]:
    with Path(path).open(encoding="utf-8") as f:
        return [Paper.from_dict(json.loads(line)) for line in f if line.strip()]
