# ResearchScout

Research-to-product retrieval and evaluation for **RAG and Copilot-style products**. ResearchScout ingests recent
arXiv papers, filters them with a documented include/exclude rubric, compares four retrieval systems against
hand-labeled relevance judgments, and writes extractive briefs in which every sentence is traceable to a source
abstract.

> Full write-up: [`docs/whitepaper.pdf`](docs/whitepaper.pdf)

![App screenshot](docs/screenshot.png)

## Headline results

12 hand-labeled queries, 461 cleaned papers (from 500 fetched), graded labels (0/1/2), paired bootstrap over queries.

| system | nDCG@10 | P@5 | MRR | recall@20 |
|---|---|---|---|---|
| BM25 | 0.639 | 0.717 | 0.903 | 0.653 |
| Dense (MiniLM) | 0.580 | 0.717 | 0.808 | 0.609 |
| Hybrid RRF | 0.665 | 0.800 | 0.819 | 0.717 |
| Hybrid RRF + cross-encoder | **0.731** | **0.867** | **1.000** | **0.744** |

- Cross-encoder reranking gives +0.092 nDCG@10 over BM25 (95% CI [-0.007, +0.214], p = 0.074): suggestive, not
  significant at n = 12.
- Dense retrieval and plain hybrid fusion are not distinguishable from BM25.
- **Quality-filter ablation:** retrieval on the cleaned corpus was equal or slightly better than on the raw one
  (nDCG@10 +0.000 to +0.028 depending on system). Because removed papers were never labeled, treat this as an upper
  bound. See [`docs/ablation.md`](docs/ablation.md).

**Caveats.** Labels come from a single annotator, with an LLM assistant advising on borderline cases; there is no
inter-annotator agreement yet. The labeling pool came from the evaluated systems, so `judged@10` is 1.0 and
`recall@20` is optimistic. Twelve queries give wide intervals.

## What is in the repo

| Component | Where | Notes |
|---|---|---|
| arXiv ingestion | `src/researchscout/ingest.py` | cached, 3 s rate limit |
| Data-quality rubric | `quality.py`, `configs/quality.yaml` | every decision logged in `data/processed/decisions.jsonl` |
| Retrieval | `retrieval.py` | BM25, dense, hybrid RRF (k=60), cross-encoder rerank |
| Evaluation | `evaluate.py`, `metrics.py` | nDCG@10, P@5, MRR, recall@20, judged@10, paired bootstrap |
| Extractive briefs + faithfulness check | `brief.py` | verbatim sentences with arXiv ids; checks numbers against sources |
| UI | `app.py` | Streamlit: search, brief, evaluation, data quality |
| Labeling tool | `label_cli.py` | terminal labeler with resume and undo |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev,retrieval,app]"
pytest                                           # 21 tests

# data (needs network access to export.arxiv.org)
python -m researchscout.cli fetch --max-results 500
python -m researchscout.cli clean

# evaluation (data/labels/to_label.csv is included)
python -m researchscout.cli eval                 # writes docs/results.md
python -m researchscout.cli ablate               # writes docs/ablation.md

# briefs and UI
python -m researchscout.cli brief --query-id q04
streamlit run app.py
```

## Method notes

- **Blind pooled labeling.** The top 10 from each system per query are merged, de-duplicated and shuffled. The
  sheet has no system names or ranks. Unjudged papers count as non-relevant.
- **Label scale.** 0 = not relevant, 1 = relevant or partly relevant, 2 = highly relevant. Labels are per
  (query, paper): judge what the paper studies, not keyword overlap.
- **Metrics.** Graded nDCG@10, P@5, MRR, recall@20, judged@10. Queries with no relevant label are excluded.
- **Faithfulness check.** A claim passes if it is verbatim in the cited abstract, or if most of its content words
  occur in one abstract sentence and every number in it also appears in the abstract.
- **Known limits.** Abstracts only; heuristic sentence selection; off-topic papers can still rank in the top five.

## Data-quality rubric

Rules run in order, and the first rejection is logged with its reason: duplicate id, abstract length, title
length, year (2022 or later), allowed arXiv categories, non-English, exclude terms, off-topic (whole-word topic
term match), near-duplicate (3-word-shingle Jaccard >= 0.85). Of 500 fetched papers, 461 were kept; drops were
35 off-topic, 3 exclude-term and 1 short-title.

`tests/make_fixture.py` builds a **synthetic** fixture (not real papers) used only to test the rules offline.

## Ethics and privacy

Only public metadata (title, abstract, authors, ids) from arXiv's API is stored. No personal data beyond author
names already public on the papers. The client respects arXiv's rate guidance. Briefs quote sources verbatim with
identifiers so readers can verify claims, and rankings should support, not replace, reading the papers.
