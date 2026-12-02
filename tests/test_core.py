from pathlib import Path

import pytest

from ragprep.core import Document, TfidfEmbedder, VectorIndex, build_chunks, chunk_document, evaluate, load_document, redact

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"


def test_redact_masks_all_pii_types():
    text, counts = redact("member Jane Example (M00042) SSN 900-12-3456, 555-201-3344, jane@example.com")
    for raw in ("Jane Example", "M00042", "900-12-3456", "555-201-3344", "jane@example.com"):
        assert raw not in text
    assert counts == {"SSN": 1, "EMAIL": 1, "PHONE": 1, "MEMBER_ID": 1, "NAME": 1}


def test_no_pii_survives_into_any_chunk():
    chunks, stats = build_chunks(DOCS)
    joined = " ".join(c.text for c in chunks)
    assert "900-12-3456" not in joined and "example.com" not in joined and "M00042" not in joined
    assert stats["pii_redactions"] >= 5


def test_chunks_overlap_and_carry_section_context():
    words = " ".join(f"w{i}" for i in range(200))
    doc = Document("d", "Doc", ["public"], f"# T\n\n## Long section\n{words}\n", "x.md")
    chunks = chunk_document(doc, max_words=50, overlap=10)
    assert len(chunks) == 5
    assert all(c.text.startswith("Doc > Long section:") for c in chunks)
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert first[-10:] == second[4:14]  # 10-word overlap after the 4-token prefix


def test_missing_front_matter_is_rejected(tmp_path):
    p = tmp_path / "bad.md"
    p.write_text("# no front matter")
    with pytest.raises(ValueError):
        load_document(p)


def test_incremental_manifest_detects_changes(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    for p in DOCS.glob("*.md"):
        (docs / p.name).write_text(p.read_text())
    manifest = tmp_path / "manifest.json"
    _, first = build_chunks(docs, manifest)
    _, second = build_chunks(docs, manifest)
    assert first["new_or_changed"] == first["chunks"] and second["new_or_changed"] == 0
    f = docs / "prior_auth.md"
    f.write_text(f.read_text().replace("5 business days", "3 business days"))
    _, third = build_chunks(docs, manifest)
    assert third["new_or_changed"] == 1


def test_access_control_filters_results():
    chunks, _ = build_chunks(DOCS)
    idx = VectorIndex(chunks, TfidfEmbedder())
    results = idx.search("prior authorization for MRI", k=5, role="member_services")
    assert results and all("member_services" in c.access for c, _ in results)
    assert idx.search("anything", role="unknown_role") == []


def test_retrieval_quality_meets_threshold():
    chunks, _ = build_chunks(DOCS)
    result = evaluate(VectorIndex(chunks, TfidfEmbedder()), ROOT / "eval" / "questions.jsonl")
    assert result["recall@3"] >= 0.8, result
