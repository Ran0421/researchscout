"""Generates a SYNTHETIC fixture (not real papers) that exercises every quality rule."""
import json, sys
from pathlib import Path

GOOD = ("We study retrieval-augmented generation for enterprise question answering and propose a reranking "
        "stage that improves answer faithfulness. We evaluate on three benchmarks, measure hallucination rates "
        "with an LLM-as-a-judge protocol, and report ablations over chunk size, embedding model and top-k "
        "retrieval depth, showing consistent gains over a BM25 baseline across all settings.")

def p(i, title, abstract, pub="2025-03-01", cats=("cs.CL",), **kw):
    return dict(paper_id=i, title=title, abstract=abstract, authors=["A. Author"], published=pub,
                categories=list(cats), journal_ref=kw.get("journal_ref"), doi=None, source="synthetic", url="")

rows = [
    p("syn.0001", "Reranking for RAG in Copilot Settings", GOOD),
    p("syn.0002", "Reranking for RAG in Copilot Settings", GOOD),                      # exact text dup, new id
    p("syn.0003", "Reranking for RAG in Copilot Settings!", GOOD + " Code is released."),  # near dup
    p("syn.0004", "Short abstract paper", "Too short to be useful for retrieval."),
    p("syn.0005", "Old Retrieval Study", GOOD, pub="2019-01-01"),
    p("syn.0006", "Protein Folding with Retrieval", GOOD + " We apply this to protein structure."),
    p("syn.0007", "A Physics Paper", "We study quantum lattice models and their spectral gaps " * 8, cats=("quant-ph",)),
    p("syn.0008", "Grounded Evaluation of LLM Answers", "We introduce an evaluation benchmark and study groundedness and hallucination in LLM answers. " * 4, cats=("cs.AI",)),
    p("syn.0009", "Graph Algorithms Survey", "We survey shortest path algorithms and their complexity on sparse graphs in detail. " * 5, cats=("cs.LG",)),
    p("syn.0001", "Reranking for RAG in Copilot Settings", GOOD),                      # repeated id
    p("syn.0010", "Dense Embedding Retrieval Study", GOOD.replace("enterprise", "open-domain").replace("three", "five").replace("BM25", "TF-IDF").replace("showing consistent gains", "and we observe notable improvements"), journal_ref="ACL 2025"),
]
out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/raw/sample_papers.jsonl")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print(f"wrote {len(rows)} synthetic rows to {out}")
