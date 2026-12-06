"""Orchestrate repeatable, idempotent document ingestion into the vector store."""
from northstar_assistant.config import Settings, settings
from northstar_assistant.ingestion.chunker import chunk_documents
from northstar_assistant.ingestion.loader import load_documents
from northstar_assistant.vectorstore.factory import get_vectorstore


def ingest_knowledge_base(cfg: Settings = settings) -> int:
    """Load, chunk, and upsert all knowledge-base documents into the vector store.

    Returns the number of chunks upserted. Never silently wipes an existing index.
    """
    documents = load_documents(cfg.knowledge_base_dir)
    chunks = chunk_documents(
        documents,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if not chunks:
        return 0

    vectorstore = get_vectorstore(cfg)
    ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    vectorstore.add_documents(documents=chunks, ids=ids)
    return len(chunks)
