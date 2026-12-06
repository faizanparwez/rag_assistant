"""Coordinates conversation history and RAG chain execution."""
from typing import Any

from northstar_assistant.chains.rag_chain import RAGChain
from northstar_assistant.memory.history import ConversationHistoryStore


class ChatService:
    """High-level service for multi-turn, session-isolated RAG conversations."""

    def __init__(
        self,
        rag_chain: RAGChain,
        history_store: ConversationHistoryStore | None = None,
    ) -> None:
        self.rag_chain = rag_chain
        self.history_store = history_store or ConversationHistoryStore()

    def ask(self, question: str, conversation_id: str = "default") -> dict[str, Any]:
        """Answer a question within a specific conversation session."""
        history = self.history_store.get_history(conversation_id)
        result = self.rag_chain.invoke(question=question, chat_history=history)
        self.history_store.add_turn(
            conversation_id=conversation_id,
            user_message=question,
            ai_message=result["answer"],
        )
        return {
            "conversation_id": conversation_id,
            "answer": result["answer"],
            "sources": result.get("sources", []),
            "tool_calls": result.get("tool_calls", []),
        }

    def reset_session(self, conversation_id: str) -> None:
        """Clear history for a given conversation_id."""
        self.history_store.clear(conversation_id)
