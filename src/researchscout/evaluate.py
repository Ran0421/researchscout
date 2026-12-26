"""Build retrieval systems, create a blind pooled labeling sheet, and evaluate against labels."""
from __future__ import annotations

import csv
import random
import statistics
from pathlib import Path

import yaml

from .ingest import read_jsonl
from .metrics import (
    judged_fraction,
    mrr,
    ndcg_at_k,
    paired_bootstrap,
    precision_at_k,
    recall_at_k,
)
from .retrieval import BM25Retriever, CrossEncoderReranker, DenseRetriever, HybridRRF

ALL_SYSTEMS = ["bm25", "dense", "hybrid_rrf", "hybrid_rrf+ce"]


def load_queries(path: str | Path) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))["queries"]


def build_systems(papers, names, dense_model="sentence-transformers/all-MiniLM-L6-v2", ce_model=None):
    """Return {name: retriever}. Dependencies are built once and shared."""
    systems = {}
    bm25 = BM25Retriever(papers)
    dense = hybrid = None
    if any(n in names for n in ("dense", "hybrid_rrf", "hybrid_rrf+ce")):
        dense = DenseRetriever(papers, model_name=dense_model)
        hybrid = HybridRRF([bm25, dense])
    for n in names:
        if n == "bm25":
            systems[n] = bm25
        elif n == "dense":
            systems[n] = dense
        elif n == "hybrid_rrf":
            systems[n] = hybrid
        elif n == "hybrid_rrf+ce":
            kw = {"model_name": ce_model} if ce_model else {}
            systems[n] = CrossEncoderReranker(hybrid, papers, **kw)
        else:
            raise ValueError(f"unknown system {n!r}; choose from {ALL_SYSTEMS}")
    return systems


def make_label_sheet(papers, queries, systems, out_path, depth=10, seed=13):
    """Pool the top-`depth` of every system per query; shuffle so rank/system is hidden.

    The sheet has NO system names or ranks, so labeling is blind to which system
    surfaced a paper. Fill `label`: 0 = not relevant, 1 = relevant, 2 = highly relevant.
    """
    by_id = {p.paper_id: p for p in papers}
    rng = random.Random(seed)
    rows = []
    for q in queries:
        pool = set()
        for s in systems.values():
            pool |= {pid for pid, _ in s.search(q["text"], depth)}
        pool = sorted(pool)
        rng.shuffle(pool)
        for pid in pool:
            p = by_id[pid]
            rows.append(
                {
                    "query_id": q["id"],
                    "query": q["text"],
                    "paper_id": pid,
                    "title": p.title,
                    "abstract": p.abstract,
                    "url": p.url,
                    "label": "",
                }
            )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return len(rows)


def read_qrels(path: str | Path) -> tuple[dict[str, dict[str, int]], int]:
    """Return ({query_id: {paper_id: label}}, n_unlabeled_rows_skipped)."""
    qrels: dict[str, dict[str, int]] = {}
    skipped = 0
    with Path(path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            lab = (row.get("label") or "").strip()
            if lab == "":
                skipped += 1
                continue
            if lab not in {"0", "1", "2"}:
                raise ValueError(f"bad label {lab!r} for {row['query_id']}/{row['paper_id']} (use 0/1/2)")
            qrels.setdefault(row["query_id"], {})[row["paper_id"]] = int(lab)
    return qrels, skipped


def evaluate(systems, queries, qrels, k=10):
    """Per-query metrics for each system. Queries with no relevant doc are excluded (nDCG undefined)."""
    usable = [q for q in queries if any(g >= 1 for g in qrels.get(q["id"], {}).values())]
    per_query = {name: [] for name in systems}
    for q in usable:
        qr = qrels[q["id"]]
        for name, s in systems.items():
            ranked = [pid for pid, _ in s.search(q["text"], max(k, 20))]
            per_query[name].append(
                {
                    "query_id": q["id"],
                    f"ndcg@{k}": ndcg_at_k(ranked, qr, k),
                    "p@5": precision_at_k(ranked, qr, 5),
                    "mrr": mrr(ranked, qr),
                    "recall@20": recall_at_k(ranked, qr, 20),
                    "judged@10": judged_fraction(ranked, qr, 10),
                }
            )
    return usable, per_query


def summarize_markdown(usable, per_query, k=10, baseline="bm25") -> str:
    metric_names = [f"ndcg@{k}", "p@5", "mrr", "recall@20", "judged@10"]
    lines = [f"Evaluated on {len(usable)} queries with at least one relevant paper.\n"]
    lines.append("| system | " + " | ".join(metric_names) + " |")
    lines.append("|---|" + "---|" * len(metric_names))
    for name, rows in per_query.items():
        vals = [statistics.mean(r[m] for r in rows) for m in metric_names]
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    if baseline in per_query and len(usable) >= 5:
        lines.append(f"\nPaired bootstrap vs `{baseline}` on nDCG@{k} (95% CI over queries):\n")
        lines.append("| system | mean diff | 95% CI | p |")
        lines.append("|---|---|---|---|")
        base = [r[f"ndcg@{k}"] for r in per_query[baseline]]
        for name, rows in per_query.items():
            if name == baseline:
                continue
            m, lo, hi, p = paired_bootstrap(base, [r[f"ndcg@{k}"] for r in rows])
            lines.append(f"| {name} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.3f} |")
    return "\n".join(lines)


def write_per_query_csv(per_query, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"system": name, **r} for name, rs in per_query.items() for r in rs]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def ablate_markdown(results, n_queries, k=10) -> str:
    """results = {"raw": (n_docs, per_query), "clean": (n_docs, per_query)} -> markdown table.

    Both corpora are scored against the SAME labels. Papers removed by the quality
    filter were never pooled for labeling, so if they surface in the raw ranking they
    count as unjudged (non-relevant) and judged@10 drops: that is the cost of noise.
    """
    (n_raw, raw), (n_clean, clean) = results["raw"], results["clean"]
    metrics = [f"ndcg@{k}", "p@5", "mrr", "recall@20", "judged@10"]
    lines = [
        f"Quality-filter ablation on {n_queries} labeled queries "
        f"(raw corpus: {n_raw} papers; cleaned: {n_clean} papers).\n",
        "| system | corpus | " + " | ".join(metrics) + " |",
        "|---|---|" + "---|" * len(metrics),
    ]
    for name in raw:
        for tag, pq in (("raw", raw), ("clean", clean)):
            vals = [statistics.mean(r[m] for r in pq[name]) for m in metrics]
            lines.append(f"| {name} | {tag} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
    lines.append(f"\nPaired bootstrap, clean minus raw, nDCG@{k} (95% CI over queries):\n")
    lines.append("| system | mean diff | 95% CI | p |")
    lines.append("|---|---|---|---|")
    for name in raw:
        a = [r[f"ndcg@{k}"] for r in raw[name]]
        b = [r[f"ndcg@{k}"] for r in clean[name]]
        m, lo, hi, p = paired_bootstrap(a, b)
        lines.append(f"| {name} | {m:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {p:.3f} |")
    return "\n".join(lines)
