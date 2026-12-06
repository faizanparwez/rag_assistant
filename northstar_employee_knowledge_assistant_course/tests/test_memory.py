"""Tests for conversation-scoped memory isolation."""
from northstar_assistant.memory.history import ConversationHistoryStore


def test_sessions_are_isolated() -> None:
    store = ConversationHistoryStore(history_window=4)
    store.add_turn("session-a", "What is the meal allowance?", "INR 1,200 per day.")
    store.add_turn("session-b", "What is the laptop refresh cycle?", "Every 3 years.")

    hist_a = store.get_history("session-a")
    hist_b = store.get_history("session-b")

    assert len(hist_a) == 2
    assert len(hist_b) == 2
    assert "meal allowance" in hist_a[0].content
    assert "laptop refresh" in hist_b[0].content
    assert "laptop refresh" not in hist_a[0].content
