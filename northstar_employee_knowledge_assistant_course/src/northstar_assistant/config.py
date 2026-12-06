"""Central settings. Extend with typed validation; never hard-code secrets."""
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    """Application configuration loaded from environment variables."""

    llm_provider: str = os.getenv("LLM_PROVIDER", "google")
    chat_model: str = os.getenv("CHAT_MODEL", "gemini-2.5-flash")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "models/embedding-001")
    google_api_key: str = os.getenv("GOOGLE_API_KEY", "")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    vector_store: str = os.getenv("VECTOR_STORE", "chroma")
    chroma_directory: str = os.getenv("CHROMA_DIRECTORY", "./.chroma")
    chroma_collection: str = os.getenv("CHROMA_COLLECTION", "northstar_knowledge")
    database_url: str = os.getenv("DATABASE_URL", "")
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "5"))
    history_window: int = int(os.getenv("HISTORY_WINDOW", "6"))
    knowledge_base_dir: str = os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base")

    def __post_init__(self) -> None:
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be positive.")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be >= 0 and < CHUNK_SIZE.")
        if self.retrieval_k <= 0:
            raise ValueError("RETRIEVAL_K must be positive.")
        if self.history_window < 0:
            raise ValueError("HISTORY_WINDOW must be >= 0.")


settings = Settings()
