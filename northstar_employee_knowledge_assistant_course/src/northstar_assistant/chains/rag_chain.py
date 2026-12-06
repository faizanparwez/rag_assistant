"""LCEL RAG chain with context formatting, abstention, and tool support."""
from typing import Any
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import ChatGoogleGenerativeAI

from northstar_assistant.chains.prompts import ABSTENTION_MESSAGE, RAG_PROMPT
from northstar_assistant.chains.tools import ASSISTANT_TOOLS
from northstar_assistant.config import Settings, settings
from northstar_assistant.retrieval.retriever import extract_sources


def get_chat_model(cfg: Settings = settings) -> BaseChatModel:
    """Construct the configured chat model."""
    return ChatGoogleGenerativeAI(
        model=cfg.chat_model,
        google_api_key=cfg.google_api_key or None,
        temperature=0,
    )


def _extract_text(content: Any) -> str:
    """Normalize LLM message content (str or list of content blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block["text"]
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and "text" in block
        ]
        if parts:
            return "\n".join(parts)
    return str(content)


def format_context(docs: list[Document]) -> str:
    """Format retrieved documents with source and section headers."""
    formatted: list[str] = []
    for doc in docs:
        meta = doc.metadata or {}
        title = meta.get("title", meta.get("source", "unknown"))
        section = meta.get("section", "General")
        source = meta.get("source", "unknown")
        formatted.append(f"[{title} - {section} | file: {source}]\n{doc.page_content}")
    return "\n\n---\n\n".join(formatted)


class RAGChain:
    """Executes retrieval, optional tool calls, and grounded answer generation."""

    def __init__(
        self,
        retriever: BaseRetriever,
        llm: BaseChatModel | None = None,
        cfg: Settings = settings,
        use_tools: bool = True,
    ) -> None:
        self.retriever = retriever
        self.llm = llm or get_chat_model(cfg)
        self.use_tools = use_tools
        self.tools_by_name = {t.name: t for t in ASSISTANT_TOOLS}

    def invoke(
        self,
        question: str,
        chat_history: list[BaseMessage] | None = None,
    ) -> dict[str, Any]:
        """Run retrieval + generation and return answer, sources, and any tool calls."""
        docs = self.retriever.invoke(question)
        if not docs:
            return {
                "answer": ABSTENTION_MESSAGE,
                "sources": [],
                "tool_calls": [],
            }

        context = format_context(docs)
        sources = extract_sources(docs)
        history = chat_history or []

        if self.use_tools and hasattr(self.llm, "bind_tools"):
            llm_with_tools = self.llm.bind_tools(ASSISTANT_TOOLS)
            messages = RAG_PROMPT.format_messages(
                context=context,
                question=question,
                chat_history=history,
            )
            ai_msg = llm_with_tools.invoke(messages)
            tool_calls_used: list[str] = []

            if getattr(ai_msg, "tool_calls", None):
                messages.append(ai_msg)
                for tc in ai_msg.tool_calls:
                    name = tc["name"]
                    tool_calls_used.append(name)
                    tool_fn = self.tools_by_name.get(name)
                    result = tool_fn.invoke(tc["args"]) if tool_fn else f"Unknown tool: {name}"
                    messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))
                final_msg = llm_with_tools.invoke(messages)
                answer = _extract_text(final_msg.content)
            else:
                answer = _extract_text(ai_msg.content)

            return {
                "answer": answer,
                "sources": sources,
                "tool_calls": tool_calls_used,
            }

        chain = RAG_PROMPT | self.llm | StrOutputParser()
        answer = chain.invoke(
            {
                "context": context,
                "question": question,
                "chat_history": history,
            }
        )
        return {
            "answer": answer,
            "sources": sources,
            "tool_calls": [],
        }
