import csv
import math
from pathlib import Path

import pytest

from researchscout.evaluate import evaluate, make_label_sheet, read_qrels, summarize_markdown
from researchscout.metrics import judged_fraction, mrr, ndcg_at_k, paired_bootstrap, precision_at_k, recall_at_k
from researchscout.retrieval import BM25Retriever, HybridRRF, rrf_fuse, tokenize
from researchscout.schema import Paper


def mk(pid, title, abstract):
    return Paper(pid, title, abstract, published="2025-01-01", categories=["cs.CL"], url=f"u/{pid}")


PAPERS = [
    mk("a", "Hallucination detection for RAG", "detecting hallucination in retrieval augmented answers faithfulness"),
    mk("b", "Chunking strategies", "document chunking segmentation sizes for retrieval augmented generation"),
    mk("c", "Cooking pasta", "boil water add salt cook pasta eight minutes"),
    mk("d", "Judging answers with LLMs", "llm as a judge bias reliability evaluating generated answers"),
]


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("The Quick RAG of LLMs") == ["quick", "rag", "llms"]


def test_bm25_ranks_relevant_first():
    r = BM25Retriever(PAPERS)
    assert r.search("hallucination detection faithfulness", 2)[0][0] == "a"
    assert r.search("llm judge bias", 1)[0][0] == "d"


def test_ndcg_perfect_and_worst():
    q = {"a": 2, "b": 1}
    assert ndcg_at_k(["a", "b", "x"], q, 10) == pytest.approx(1.0)
    assert ndcg_at_k(["x", "y", "z"], q, 10) == 0.0
    # swapping the two relevant docs lowers the score
    assert 0 < ndcg_at_k(["b", "a"], q, 10) < 1


def test_ndcg_hand_computed():
    # gains [1,0,2]; DCG = (2^1-1)/log2(2) + 0 + (2^2-1)/log2(4) = 1 + 1.5 = 2.5
    # ideal [2,1]: 3/1 + 1/log2(3) = 3 + 0.6309 = 3.6309
    q = {"a": 1, "c": 2}
    expected = 2.5 / (3 + 1 / math.log2(3))
    assert ndcg_at_k(["a", "b", "c"], q, 10) == pytest.approx(expected)


def test_other_metrics():
    q = {"a": 1, "b": 0, "c": 2}
    assert precision_at_k(["a", "b", "c", "d"], q, 4) == 0.5
    assert mrr(["b", "d", "c"], q) == pytest.approx(1 / 3)
    assert recall_at_k(["a", "x"], q, 20) == 0.5
    assert judged_fraction(["a", "x", "b", "y"], q, 4) == 0.5


def test_rrf_prefers_docs_ranked_high_in_both():
    fused = rrf_fuse([["a", "b", "c"], ["b", "a", "d"]])
    assert [p for p, _ in fused[:2]] == ["a", "b"] or [p for p, _ in fused[:2]] == ["b", "a"]
    assert {p for p, _ in fused[:2]} == {"a", "b"}
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


def test_hybrid_with_two_bm25_variants_runs():
    r = BM25Retriever(PAPERS)
    h = HybridRRF([r, r])
    assert h.search("retrieval chunking", 3)[0][0] == "b"


def test_label_sheet_is_blind_and_pooled(tmp_path):
    r = BM25Retriever(PAPERS)
    qs = [{"id": "q1", "text": "hallucination faithfulness"}, {"id": "q2", "text": "chunking retrieval"}]
    out = tmp_path / "sheet.csv"
    n = make_label_sheet(PAPERS, qs, {"bm25": r, "hyb": HybridRRF([r])}, out, depth=2)
    rows = list(csv.DictReader(out.open()))
    assert n == len(rows) and rows
    assert set(rows[0]) == {"query_id", "query", "paper_id", "title", "abstract", "url", "label"}
    # pooled union: no duplicate (query, paper) pairs even though two systems retrieved the same docs
    pairs = [(r_["query_id"], r_["paper_id"]) for r_ in rows]
    assert len(pairs) == len(set(pairs))
    assert all(r_["label"] == "" for r_ in rows)


def test_qrels_roundtrip_and_validation(tmp_path):
    f = tmp_path / "l.csv"
    f.write_text("query_id,query,paper_id,title,abstract,url,label\nq1,x,a,t,ab,u,2\nq1,x,b,t,ab,u,\nq1,x,c,t,ab,u,0\n")
    qrels, skipped = read_qrels(f)
    assert qrels == {"q1": {"a": 2, "c": 0}} and skipped == 1
    f.write_text("query_id,query,paper_id,title,abstract,url,label\nq1,x,a,t,ab,u,5\n")
    with pytest.raises(ValueError):
        read_qrels(f)


def test_evaluate_end_to_end_and_excludes_queries_without_relevant():
    r = BM25Retriever(PAPERS)
    qs = [
        {"id": "q1", "text": "hallucination faithfulness detection"},
        {"id": "q2", "text": "llm judge bias"},
        {"id": "q3", "text": "nothing relevant here"},
    ]
    qrels = {"q1": {"a": 2, "b": 0}, "q2": {"d": 1}, "q3": {"c": 0}}
    usable, pq = evaluate({"bm25": r}, qs, qrels)
    assert [q["id"] for q in usable] == ["q1", "q2"]
    assert all(row["ndcg@10"] == pytest.approx(1.0) for row in pq["bm25"])
    assert "bm25" in summarize_markdown(usable, pq)


def test_paired_bootstrap_detects_clear_gain():
    a = [0.2, 0.3, 0.25, 0.3, 0.2, 0.35, 0.3, 0.25]
    b = [x + 0.2 for x in a]
    mean, lo, hi, p = paired_bootstrap(a, b, n=2000)
    assert mean == pytest.approx(0.2) and lo > 0 and p < 0.01
    _, lo2, hi2, p2 = paired_bootstrap(a, a, n=2000)
    assert lo2 <= 0 <= hi2 and p2 == 1.0
