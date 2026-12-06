"""Tests for document chunking and metadata preservation."""
from langchain_core.documents import Document

from northstar_assistant.ingestion.chunker import chunk_documents


def test_chunk_preserves_metadata_and_stable_ids() -> None:
    doc = Document(
        page_content="# Meals\nDomestic meal allowance is INR 1,200 per full day.",
        metadata={
            "source": "01_travel_and_expense_policy.md",
            "title": "Travel and Expense Policy",
            "version": "2.1",
            "effective_date": "2026-01-01",
        },
    )

    chunks_first = chunk_documents([doc], chunk_size=200, chunk_overlap=20)
    chunks_second = chunk_documents([doc], chunk_size=200, chunk_overlap=20)

    assert len(chunks_first) >= 1
    meta = chunks_first[0].metadata
    assert meta["source"] == "01_travel_and_expense_policy.md"
    assert meta["title"] == "Travel and Expense Policy"
    assert meta["section"] == "Meals"
    assert meta["version"] == "2.1"
    assert meta["chunk_id"] == chunks_second[0].metadata["chunk_id"]
