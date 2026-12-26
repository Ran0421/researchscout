from pathlib import Path
from researchscout.ingest import parse_atom, read_jsonl
from researchscout.quality import QualityConfig, filter_papers, summarize
from researchscout.schema import Paper

ROOT = Path(__file__).resolve().parents[1]
CFG = QualityConfig.from_yaml(ROOT / "configs" / "quality.yaml")
PAPERS = read_jsonl(ROOT / "data" / "raw" / "sample_papers.jsonl")


def reasons():
    kept, decisions = filter_papers(PAPERS, CFG)
    return kept, {(d.paper_id, d.rule) for d in decisions}, decisions


def test_every_paper_gets_exactly_one_decision():
    _, _, decisions = reasons()
    assert len(decisions) == len(PAPERS)


def test_expected_drop_reasons():
    _, r, _ = reasons()
    assert ("syn.0004", "min_abstract_words") in r
    assert ("syn.0005", "min_year") in r
    assert ("syn.0006", "exclude_term") in r
    assert ("syn.0007", "category") in r
    assert ("syn.0009", "off_topic") in r
    assert ("syn.0002", "near_duplicate") in r
    assert ("syn.0003", "near_duplicate") in r
    assert ("syn.0001", "duplicate_id") in r


def test_kept_papers():
    kept, _, _ = reasons()
    ids = {p.paper_id for p in kept}
    assert {"syn.0001", "syn.0008", "syn.0010"} <= ids
    assert "syn.0002" not in ids


def test_whole_word_matching_avoids_substring_hits():
    p = Paper("x", "Storage Systems Overview Paper", "We study storage and garbage collection " * 10,
              published="2025-01-01", categories=["cs.LG"])
    kept, _ = filter_papers([p], CFG)
    assert kept == []  # "rag" inside "storage"/"garbage" must not count as a topic hit


def test_summary_counts_add_up():
    _, _, decisions = reasons()
    s = summarize(decisions)
    assert s["kept"] + s["dropped"] == s["total"] == len(PAPERS)


def test_parse_atom():
    xml = """<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
    <entry><id>http://arxiv.org/abs/2501.01234v2</id><title> A  Title
    Here </title><summary> Some   abstract. </summary><published>2025-01-03T10:00:00Z</published>
    <author><name>Jane Doe</name></author><category term="cs.CL"/>
    <arxiv:journal_ref>ACL 2025</arxiv:journal_ref></entry></feed>"""
    (p,) = parse_atom(xml)
    assert p.paper_id == "2501.01234" and p.title == "A Title Here"
    assert p.published == "2025-01-03" and p.categories == ["cs.CL"] and p.peer_reviewed_hint
