"""Conversation-scoped short-term memory keyed by conversation_id."""
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage

from northstar_assistant.config import settings


class ConversationHistoryStore:
    """Isolated per-session chat history store."""

    def __init__(self, history_window: int | None = None) -> None:
        self.history_window = (
            history_window if history_window is not None else settings.history_window
        )
        self._sessions: dict[str, InMemoryChatMessageHistory] = {}

    def _get_session(self, conversation_id: str) -> InMemoryChatMessageHistory:
        if not conversation_id:
            raise ValueError("conversation_id must be a non-empty string.")
        if conversation_id not in self._sessions:
            self._sessions[conversation_id] = InMemoryChatMessageHistory()
        return self._sessions[conversation_id]

    def get_history(self, conversation_id: str) -> list[BaseMessage]:
        """Return the recent messages for a session, bounded by history_window turns."""
        messages = self._get_session(conversation_id).messages
        if self.history_window == 0:
            return []
        max_messages = self.history_window * 2
        return list(messages[-max_messages:])

    def add_turn(self, conversation_id: str, user_message: str, ai_message: str) -> None:
        """Append a user/assistant turn to the specified session."""
        session = self._get_session(conversation_id)
        session.add_user_message(user_message)
        session.add_ai_message(ai_message)

    def clear(self, conversation_id: str) -> None:
        """Clear history for a single session."""
        if conversation_id in self._sessions:
            self._sessions[conversation_id].clear()
