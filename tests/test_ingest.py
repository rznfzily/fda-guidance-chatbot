import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("pypdf")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ingest_documents.py"
spec = importlib.util.spec_from_file_location("ingest_pdfs", SCRIPT)
ingest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingest)

GUIDANCE = {
    "title": "Example Guidance",
    "pdf_url": "https://www.fda.gov/media/1/download",
    "issue_date": "08/03/2021",
    "fda_organization": "Center for Drug Evaluation and Research",
    "topic": "Clinical",
    "guidance_status": "Final",
}


def test_clean_pdf_pages_removes_running_header_and_bullets():
    def page(i):
        lines = [f"Distinct body line {i}-{j} on a unique topic {'x' * j}." for j in range(8)]
        lines.insert(4, f"• bullet point {i}")
        return "Running Header\n" + "\n".join(lines) + f"\nPage {i}"

    text = ingest.clean_pdf_pages([page(i) for i in range(1, 6)])
    assert "Running Header" not in text
    assert "- bullet point 3" in text
    assert "Distinct body line 3-4" in text


def test_chunks_carry_metadata_and_parent_link():
    text = "\n\n".join(f"Paragraph {i}. " + "Bioequivalence studies compare drug products. " * 12 for i in range(20))
    chunks = ingest.create_parent_child_chunks(text, GUIDANCE)
    assert chunks
    first = chunks[0]
    assert first.metadata["source"] == GUIDANCE["pdf_url"]
    assert first.metadata["issue_year"] == 2021
    assert first.metadata["source_type"] == "pdf"
    assert first.page_content.startswith("DOCUMENT: Example Guidance")
    assert "FDA ORGANIZATION" in first.metadata["parent_chunk"]
    assert len({c.metadata["parent_id"] for c in chunks}) > 1


def test_short_children_are_not_indexed():
    chunks = ingest.create_parent_child_chunks("Too short.", GUIDANCE)
    assert chunks == []


def test_chunk_ids_depend_on_source_url():
    text = "Some guidance text. " * 40
    other = dict(GUIDANCE, pdf_url="https://www.fda.gov/media/2/download")
    ids_a = {c.metadata["chunk_id"] for c in ingest.create_parent_child_chunks(text, GUIDANCE)}
    ids_b = {c.metadata["chunk_id"] for c in ingest.create_parent_child_chunks(text, other)}
    assert ids_a and ids_b and ids_a.isdisjoint(ids_b)
