"""Tests for RAG chain abstention and happy path."""
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.retrievers import BaseRetriever

from northstar_assistant.chains.prompts import ABSTENTION_MESSAGE
from northstar_assistant.chains.rag_chain import RAGChain


class _StaticRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list[Document]:
        return self.docs


def test_rag_chain_abstains_on_empty_context() -> None:
    retriever = _StaticRetriever(docs=[])
    llm = FakeListChatModel(responses=["Should not be called"])
    chain = RAGChain(retriever=retriever, llm=llm, use_tools=False)

    result = chain.invoke("What is the Mars travel policy?")

    assert result["answer"] == ABSTENTION_MESSAGE
    assert result["sources"] == []


def test_rag_chain_happy_path() -> None:
    doc = Document(
        page_content="Domestic meal allowance is INR 1,200 per full travel day.",
        metadata={
            "source": "01_travel_and_expense_policy.md",
            "title": "Travel and Expense Policy",
            "section": "Meals and incidentals",
        },
    )
    retriever = _StaticRetriever(docs=[doc])
    llm = FakeListChatModel(
        responses=["The standard domestic meal allowance is INR 1,200 per full travel day [Travel and Expense Policy - Meals and incidentals]."]
    )
    chain = RAGChain(retriever=retriever, llm=llm, use_tools=False)

    result = chain.invoke("What is the standard domestic meal allowance?")

    assert "INR 1,200" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["source"] == "01_travel_and_expense_policy.md"
