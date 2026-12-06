"""Backend-independent retriever construction."""
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever

from northstar_assistant.config import Settings, settings
from northstar_assistant.vectorstore.factory import get_vectorstore


def get_retriever(
    vectorstore: VectorStore | None = None,
    k: int | None = None,
    cfg: Settings = settings,
) -> VectorStoreRetriever:
    """Create a similarity retriever with configurable k."""
    store = vectorstore or get_vectorstore(cfg)
    top_k = k if k is not None else cfg.retrieval_k
    return store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )


def extract_sources(docs: list[Document]) -> list[dict[str, str]]:
    """Extract deduplicated source metadata from retrieved documents."""
    seen: set[str] = set()
    sources: list[dict[str, str]] = []
    for doc in docs:
        meta = doc.metadata or {}
        source = str(meta.get("source", "unknown"))
        section = str(meta.get("section", "General"))
        key = f"{source}::{section}"
        if key in seen:
            continue
        seen.add(key)
        sources.append(
            {
                "source": source,
                "title": str(meta.get("title", source)),
                "section": section,
                "version": str(meta.get("version", "")),
                "effective_date": str(meta.get("effective_date", "")),
                "chunk_id": str(meta.get("chunk_id", "")),
            }
        )
    return sources
