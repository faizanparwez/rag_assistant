"""LangChain tools for the Northstar Knowledge Assistant."""
from langchain_core.tools import tool

from northstar_assistant.retrieval.retriever import get_retriever


@tool
def search_policy_docs(query: str) -> str:
    """Search the Northstar policy knowledge base for specific policy details."""
    retriever = get_retriever()
    docs = retriever.invoke(query)
    if not docs:
        return "No matching policy documents found."

    results = []
    for doc in docs:
        meta = doc.metadata or {}
        source = meta.get("source", "unknown")
        section = meta.get("section", "General")
        results.append(f"[{source} - {section}]\n{doc.page_content}")
    return "\n\n---\n\n".join(results)


@tool
def calculate_allowance(daily_rate: float, days: int, currency: str = "INR") -> str:
    """Calculate total travel or meal allowance given a daily rate and number of days."""
    if days < 0 or daily_rate < 0:
        return "Days and daily_rate must be non-negative."
    total = daily_rate * days
    return f"{currency} {total:,.2f} ({days} day(s) at {currency} {daily_rate:,.2f}/day)"


@tool
def get_approval_boundary() -> str:
    """Return Northstar's rule on what the assistant can and cannot approve."""
    return (
        "The Northstar Knowledge Assistant provides policy information only. "
        "It cannot approve leave, expenses, access requests, or policy exceptions."
    )


ASSISTANT_TOOLS = [search_policy_docs, calculate_allowance, get_approval_boundary]
