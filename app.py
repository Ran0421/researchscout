"""ResearchScout UI. Run: streamlit run app.py"""
from pathlib import Path

import streamlit as st

from researchscout.brief import build_brief, check_faithfulness, faithfulness_summary
from researchscout.evaluate import build_systems, load_queries
from researchscout.ingest import read_jsonl

PAPERS = "data/processed/papers_clean.jsonl"
QUERIES = "configs/queries.yaml"
SYSTEMS = ["bm25", "dense", "hybrid_rrf", "hybrid_rrf+ce"]

st.set_page_config(page_title="ResearchScout", layout="wide")


@st.cache_resource(show_spinner="Loading corpus and retrieval models (first run only)...")
def load():
    papers = read_jsonl(PAPERS)
    return papers, {p.paper_id: p for p in papers}, build_systems(papers, SYSTEMS)


def show_file(path, empty_msg):
    f = Path(path)
    if f.exists():
        st.markdown(f.read_text(encoding="utf-8"))
    else:
        st.info(empty_msg)


if not Path(PAPERS).exists():
    st.error(f"{PAPERS} not found. Run `fetch` and `clean` first, and start the app from the project folder.")
    st.stop()

papers, by_id, systems = load()
queries = load_queries(QUERIES)

st.title("ResearchScout")
st.caption(f"Research-to-product retrieval over {len(papers)} cleaned arXiv papers. "
           "Briefs are extractive: every sentence is copied from a cited abstract.")

tab_search, tab_eval, tab_quality = st.tabs(["Search and brief", "Evaluation", "Data quality"])

with tab_search:
    c1, c2, c3 = st.columns([3, 2, 1])
    preset = c1.selectbox("Labeled query", ["(custom)"] + [f"{q['id']}: {q['text']}" for q in queries])
    custom = c1.text_input("Or type your own query", "")
    system_name = c2.selectbox("Retrieval system", SYSTEMS, index=3)
    k = c3.slider("Top k", 3, 15, 5)

    query = custom.strip() or (preset.split(": ", 1)[1] if preset != "(custom)" else "")
    if not query:
        st.info("Pick a labeled query or type one.")
    else:
        ranked = systems[system_name].search(query, k)
        left, right = st.columns([1, 1])
        with left:
            st.subheader(f"Ranked results ({system_name})")
            for i, (pid, score) in enumerate(ranked, 1):
                p = by_id[pid]
                with st.expander(f"{i}. {p.title}  ·  score {score:.3f}"):
                    st.caption(f"arXiv:{pid} · {p.published[:10]} · {', '.join(p.categories)}")
                    st.write(p.abstract)
                    st.markdown(f"[Open on arXiv]({p.url})")
        with right:
            st.subheader("Brief")
            md, claims = build_brief(query, ranked, by_id, k)
            res = check_faithfulness(claims, by_id)
            ok = all(r["passed"] for r in res)
            (st.success if ok else st.error)(faithfulness_summary(res))
            st.markdown(md)
            st.download_button("Download brief (.md)", md, file_name="brief.md")

with tab_eval:
    st.subheader("Retrieval comparison (hand-labeled, 12 queries)")
    show_file("docs/results.md", "Run `python -m researchscout.cli eval` to create docs/results.md.")
    st.subheader("Quality-filter ablation")
    show_file("docs/ablation.md", "Run `python -m researchscout.cli ablate` to create docs/ablation.md.")
    st.caption("Labels are single-annotator and pooled from these systems' own top-10, so judged@10 is 1.0 "
               "and recall@20 is optimistic. Confidence intervals are paired bootstrap over queries.")

with tab_quality:
    st.subheader("Include/exclude decisions")
    dec = Path("data/processed/decisions.jsonl")
    if dec.exists():
        import json
        import pandas as pd

        rows = [json.loads(line) for line in dec.read_text(encoding="utf-8").splitlines() if line.strip()]
        df = pd.DataFrame(rows)
        st.write(f"{int(df['kept'].sum())} kept, {int((~df['kept']).sum())} dropped of {len(df)}")
        dropped = df[~df["kept"]]
        if len(dropped):
            st.bar_chart(dropped["rule"].value_counts())
            dropped = dropped.assign(title=dropped["paper_id"].map(lambda i: by_id[i].title if i in by_id else ""))
            st.dataframe(dropped[["paper_id", "rule", "detail"]])
    else:
        st.info("Run `python -m researchscout.cli clean` to create the decision log.")
