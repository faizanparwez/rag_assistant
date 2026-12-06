"""FastAPI application exposing ingestion and chat endpoints."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from northstar_assistant.chains.rag_chain import RAGChain
from northstar_assistant.ingestion.indexer import ingest_knowledge_base
from northstar_assistant.retrieval.retriever import get_retriever
from northstar_assistant.services.chat_service import ChatService

app = FastAPI(title="Northstar Employee Knowledge Assistant API", version="1.0.0")

_chat_service: ChatService | None = None


def get_chat_service() -> ChatService:
    global _chat_service
    if _chat_service is None:
        retriever = get_retriever()
        rag_chain = RAGChain(retriever=retriever)
        _chat_service = ChatService(rag_chain=rag_chain)
    return _chat_service


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    conversation_id: str = Field(default="default", min_length=1)


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    sources: list[dict[str, str]]
    tool_calls: list[str]


class ResetRequest(BaseModel):
    conversation_id: str = Field(..., min_length=1)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
def ingest() -> dict[str, int]:
    chunks_indexed = ingest_knowledge_base()
    return {"chunks_indexed": chunks_indexed}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    service = get_chat_service()
    result = service.ask(question=request.question, conversation_id=request.conversation_id)
    return ChatResponse(**result)


@app.post("/reset")
def reset(request: ResetRequest) -> dict[str, str]:
    service = get_chat_service()
    service.reset_session(request.conversation_id)
    return {"status": "cleared", "conversation_id": request.conversation_id}
