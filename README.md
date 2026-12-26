# ResearchScout

Research-to-product tech-transfer assistant for **LLM/RAG evaluation and retrieval in Copilot-style products**.
It ingests recent papers, applies a documented include/exclude rubric, retrieves and ranks them against product
questions, and (next stages) generates grounded tech-transfer briefs.

## Status

| Stage | State |
|---|---|
| Ingestion (arXiv client, cache, JSONL) | done |
| Data-quality module (logged rubric, dedupe) | done, unit-tested |
| Retrieval: BM25, dense, hybrid RRF, cross-encoder re-rank | done, BM25/RRF/metrics unit-tested; dense and CE run locally |
| Brief generator + faithfulness check | next |
| Blind pooled labeling sheet + eval harness (nDCG@10, P@5, MRR, bootstrap CIs) | done; needs your labels |
| Quality-filter ablation | next |
| FastAPI + Streamlit | next |

## Quickstart

```bash
pip install -e ".[dev]"
python -m researchscout.cli fetch --max-results 500     # needs network access to export.arxiv.org
python -m researchscout.cli clean                       # applies configs/quality.yaml, writes decisions.jsonl
pytest
```

## Evaluation workflow

```bash
pip install -e ".[dev,retrieval]"          # adds rank-bm25, sentence-transformers
python -m researchscout.cli label-sheet    # writes data/labels/to_label.csv (blind, pooled, shuffled)
# open the CSV, fill `label` per row: 0 = not relevant, 1 = relevant, 2 = highly relevant
python -m researchscout.cli eval           # writes docs/results.md and data/processed/per_query.csv
```

Method notes (put these in the white paper):
- Pooling: top-10 from every system per query are merged, de-duplicated and shuffled. System names and ranks are
  not in the sheet, so labeling is blind to which system found a paper.
- Unjudged papers count as non-relevant. This slightly favors systems that contributed to the pool; the
  `judged@10` column shows how much of each top-10 was actually labeled.
- `recall@20` is recall against the pooled relevant set, not true recall over the corpus.
- Differences are tested with a paired bootstrap over queries. With ~12 queries, treat CIs as indicative.
- Label with the title and abstract only, using one fixed standard, and write the standard down.

`tests/make_fixture.py` generates a **synthetic** fixture (not real papers) used only to test the quality rules offline.

## Data-quality rubric (configs/quality.yaml)

Rules run in order; the first rejection is logged with its reason in `data/processed/decisions.jsonl`:
duplicate id, abstract length, title length, year, allowed arXiv categories, non-English, exclude terms,
off-topic (whole-word topic term match), near-duplicate (3-word-shingle Jaccard >= 0.85).

## Ethics and privacy

Only public metadata (title, abstract, authors, ids) from arXiv's API is stored. No personal data beyond author
names already public on the papers. Respect arXiv's rate limit (the client waits 3s between calls) and credit
sources in any generated brief.
