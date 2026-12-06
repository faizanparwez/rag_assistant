"""Vector store factory. Keeps backend construction behind one interface."""
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from northstar_assistant.config import Settings, settings


def get_embeddings(cfg: Settings = settings) -> Embeddings:
    """Create the configured embedding model."""
    return GoogleGenerativeAIEmbeddings(
        model=cfg.embedding_model,
        google_api_key=cfg.google_api_key or None,
    )


def get_vectorstore(cfg: Settings = settings, embeddings: Embeddings | None = None) -> Chroma:
    """Create and return the configured persistent vector store."""
    if cfg.vector_store.lower() != "chroma":
        raise ValueError(f"Unsupported vector store '{cfg.vector_store}'. Only 'chroma' is configured.")

    emb = embeddings or get_embeddings(cfg)
    return Chroma(
        collection_name=cfg.chroma_collection,
        embedding_function=emb,
        persist_directory=cfg.chroma_directory,
    )
