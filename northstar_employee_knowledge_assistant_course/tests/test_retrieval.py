"""Tests for retriever construction and source metadata extraction."""
from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.embeddings import DeterministicFakeEmbedding

from northstar_assistant.retrieval.retriever import extract_sources, get_retriever


def test_retriever_returns_source_metadata() -> None:
    embeddings = DeterministicFakeEmbedding(size=8)
    docs = [
        Document(
            page_content="Domestic meal allowance is INR 1,200 per full day.",
            metadata={
                "source": "01_travel_and_expense_policy.md",
                "title": "Travel and Expense Policy",
                "section": "Meals and incidentals",
                "version": "2.1",
                "effective_date": "2026-01-01",
                "chunk_id": "chunk-1",
            },
        )
    ]
    store = InMemoryVectorStore.from_documents(docs, embedding=embeddings)
    retriever = get_retriever(vectorstore=store, k=1)

    results = retriever.invoke("meal allowance")
    sources = extract_sources(results)

    assert len(results) == 1
    assert len(sources) == 1
    assert sources[0]["source"] == "01_travel_and_expense_policy.md"
    assert sources[0]["section"] == "Meals and incidentals"
