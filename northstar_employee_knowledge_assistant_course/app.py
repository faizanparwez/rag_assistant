"""Streamlit frontend for the Northstar Employee Knowledge Assistant."""
import uuid
import streamlit as st

from northstar_assistant.chains.rag_chain import RAGChain
from northstar_assistant.ingestion.indexer import ingest_knowledge_base
from northstar_assistant.retrieval.retriever import get_retriever
from northstar_assistant.services.chat_service import ChatService

st.set_page_config(page_title="Northstar Knowledge Assistant", page_icon="🧭", layout="centered")


@st.cache_resource
def load_chat_service() -> ChatService:
    """Initialize and cache the RAG ChatService across Streamlit reruns."""
    retriever = get_retriever()
    rag_chain = RAGChain(retriever=retriever)
    return ChatService(rag_chain=rag_chain)


if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = f"st-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

chat_service = load_chat_service()

with st.sidebar:
    st.header("Session & Knowledge Base")
    st.text_input("Conversation ID", key="conversation_id", disabled=True)

    if st.button("New Conversation"):
        st.session_state.conversation_id = f"st-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

    st.divider()
    if st.button("Ingest Knowledge Base"):
        with st.spinner("Indexing policy documents..."):
            count = ingest_knowledge_base()
        st.success(f"Indexed {count} chunks.")

st.title("Northstar Employee Knowledge Assistant")
st.caption("Ask questions about Northstar policies. Answers are grounded in the knowledge base.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Sources"):
                for src in msg["sources"]:
                    st.write(f"- **{src['title']}** — {src['section']} (`{src['source']}`)")
        if msg.get("tool_calls"):
            st.caption(f"Tools used: {', '.join(msg['tool_calls'])}")

if prompt := st.chat_input("Ask a policy question..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = chat_service.ask(
                question=prompt,
                conversation_id=st.session_state.conversation_id,
            )
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Sources"):
                for src in result["sources"]:
                    st.write(f"- **{src['title']}** — {src['section']} (`{src['source']}`)")
        if result["tool_calls"]:
            st.caption(f"Tools used: {', '.join(result['tool_calls'])}")

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "tool_calls": result["tool_calls"],
        }
    )
