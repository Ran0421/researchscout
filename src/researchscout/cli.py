"""CLI: `python -m researchscout.cli fetch|clean ...`"""
from __future__ import annotations

import argparse
import json

from .ingest import ArxivClient, build_query, read_jsonl, write_jsonl
from .quality import QualityConfig, filter_papers, summarize, write_decision_log

DEFAULT_TERMS = [
    "retrieval augmented generation",
    "retrieval-augmented generation",
    "LLM-as-a-judge",
    "RAG evaluation",
    "hallucination detection",
    "reranking",
]
DEFAULT_CATS = ["cs.CL", "cs.IR", "cs.LG", "cs.AI"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="researchscout")
    sub = ap.add_subparsers(dest="cmd", required=True)

    f = sub.add_parser("fetch", help="download papers from arXiv into JSONL")
    f.add_argument("--out", default="data/raw/papers.jsonl")
    f.add_argument("--max-results", type=int, default=500)

    c = sub.add_parser("clean", help="apply include/exclude rubric")
    c.add_argument("--inp", default="data/raw/papers.jsonl")
    c.add_argument("--out", default="data/processed/papers_clean.jsonl")
    c.add_argument("--log", default="data/processed/decisions.jsonl")
    c.add_argument("--config", default="configs/quality.yaml")

    ls = sub.add_parser("label-sheet", help="build a blind pooled CSV for hand labeling")
    ls.add_argument("--papers", default="data/processed/papers_clean.jsonl")
    ls.add_argument("--queries", default="configs/queries.yaml")
    ls.add_argument("--out", default="data/labels/to_label.csv")
    ls.add_argument("--depth", type=int, default=10, help="pool top-N per system per query")
    ls.add_argument("--systems", default="bm25,dense,hybrid_rrf,hybrid_rrf+ce")
    ls.add_argument("--force", action="store_true", help="overwrite an existing sheet (destroys labels!)")

    ev = sub.add_parser("eval", help="evaluate systems against labeled CSV")
    ev.add_argument("--papers", default="data/processed/papers_clean.jsonl")
    ev.add_argument("--queries", default="configs/queries.yaml")
    ev.add_argument("--labels", default="data/labels/to_label.csv")
    ev.add_argument("--systems", default="bm25,dense,hybrid_rrf,hybrid_rrf+ce")
    ev.add_argument("--out-md", default="docs/results.md")
    ev.add_argument("--out-csv", default="data/processed/per_query.csv")

    ab = sub.add_parser("ablate", help="retrieval on raw vs quality-filtered corpus, same labels")
    ab.add_argument("--raw", default="data/raw/papers.jsonl")
    ab.add_argument("--clean", default="data/processed/papers_clean.jsonl")
    ab.add_argument("--queries", default="configs/queries.yaml")
    ab.add_argument("--labels", default="data/labels/to_label.csv")
    ab.add_argument("--systems", default="bm25,dense,hybrid_rrf,hybrid_rrf+ce")
    ab.add_argument("--out-md", default="docs/ablation.md")

    br = sub.add_parser("brief", help="extractive research brief + faithfulness check")
    br.add_argument("--papers", default="data/processed/papers_clean.jsonl")
    br.add_argument("--queries", default="configs/queries.yaml")
    br.add_argument("--query-id", default=None, help="id from queries.yaml, e.g. q04")
    br.add_argument("--query", default=None, help="free-text query instead of --query-id")
    br.add_argument("--k", type=int, default=5)
    br.add_argument("--system", default="hybrid_rrf+ce")
    br.add_argument("--out-dir", default="docs/briefs")

    args = ap.parse_args(argv)
    if args.cmd == "brief":
        from pathlib import Path

        from .brief import build_brief, check_faithfulness, faithfulness_summary
        from .evaluate import build_systems, load_queries

        if not (args.query_id or args.query):
            raise SystemExit("give --query-id qNN or --query 'free text'")
        if args.query_id:
            hit = [q for q in load_queries(args.queries) if q["id"] == args.query_id]
            if not hit:
                raise SystemExit(f"unknown query id {args.query_id}")
            text, tag = hit[0]["text"], args.query_id
        else:
            text, tag = args.query, "custom"
        papers = read_jsonl(args.papers)
        by_id = {p.paper_id: p for p in papers}
        system = build_systems(papers, [args.system])[args.system]
        ranked = system.search(text, args.k)
        md, claims = build_brief(text, ranked, by_id, args.k)
        res = check_faithfulness(claims, by_id)
        md += "\n---\n" + faithfulness_summary(res) + "\n"
        bad = [r for r in res if not r["passed"]]
        for r in bad:
            md += f"- UNSUPPORTED [{r['paper_id']}] {r['claim']} ({r['reason']})\n"
        out = Path(args.out_dir) / f"{tag}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(md)
        print(f"saved to {out}")
        return
    if args.cmd == "ablate":
        from pathlib import Path

        from .evaluate import ablate_markdown, build_systems, evaluate, load_queries, read_qrels

        queries = load_queries(args.queries)
        qrels, _ = read_qrels(args.labels)
        names = args.systems.split(",")
        results = {}
        for tag, path in (("raw", args.raw), ("clean", args.clean)):
            papers = read_jsonl(path)
            usable, pq = evaluate(build_systems(papers, names), queries, qrels)
            results[tag] = (len(papers), pq)
        if not usable:
            raise SystemExit("No usable labeled queries; run labeling first.")
        md = ablate_markdown(results, len(usable))
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")
        print(md)
        return
    if args.cmd in ("label-sheet", "eval"):
        from pathlib import Path

        from .evaluate import (
            build_systems,
            evaluate,
            load_queries,
            make_label_sheet,
            read_qrels,
            summarize_markdown,
            write_per_query_csv,
        )

        papers = read_jsonl(args.papers)
        queries = load_queries(args.queries)
        names = args.systems.split(",")
        systems = build_systems(papers, names)
        if args.cmd == "label-sheet":
            if Path(args.out).exists() and not args.force:
                raise SystemExit(f"{args.out} exists; refusing to overwrite your labels (use --force).")
            n = make_label_sheet(papers, queries, systems, args.out, depth=args.depth)
            print(f"wrote {n} rows to {args.out}. Fill the `label` column: 0/1/2.")
        else:
            qrels, skipped = read_qrels(args.labels)
            if skipped:
                print(f"note: {skipped} rows have no label yet and are ignored")
            usable, per_query = evaluate(systems, queries, qrels)
            if not usable:
                n_lab = sum(len(v) for v in qrels.values())
                raise SystemExit(
                    f"No query has a relevant paper yet ({n_lab} labeled rows found). Fill the `label` column "
                    f"in {args.labels} (0/1/2), save as CSV, and make sure each query has at least one 1 or 2."
                )
            md = summarize_markdown(usable, per_query)
            if len(usable) < len(queries):
                dropped = sorted({q["id"] for q in queries} - {q["id"] for q in usable})
                print(f"note: queries excluded (no relevant paper labeled): {', '.join(dropped)}")
            Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_md).write_text(md + "\n", encoding="utf-8")
            write_per_query_csv(per_query, args.out_csv)
            print(md)
    elif args.cmd == "fetch":
        client = ArxivClient()
        n = write_jsonl(client.search(build_query(DEFAULT_TERMS, DEFAULT_CATS), args.max_results), args.out)
        print(f"wrote {n} papers to {args.out}")
    else:
        papers = read_jsonl(args.inp)
        cfg = QualityConfig.from_yaml(args.config)
        kept, decisions = filter_papers(papers, cfg)
        write_jsonl(kept, args.out)
        write_decision_log(decisions, args.log)
        print(json.dumps(summarize(decisions), indent=2))


if __name__ == "__main__":
    main()
