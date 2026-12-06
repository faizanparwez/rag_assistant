"""Command-line interface for ingestion and interactive Q&A."""
import argparse

from northstar_assistant.chains.rag_chain import RAGChain
from northstar_assistant.ingestion.indexer import ingest_knowledge_base
from northstar_assistant.retrieval.retriever import get_retriever
from northstar_assistant.services.chat_service import ChatService


def build_chat_service() -> ChatService:
    """Construct the default ChatService."""
    retriever = get_retriever()
    rag_chain = RAGChain(retriever=retriever)
    return ChatService(rag_chain=rag_chain)


def run_chat(session_id: str) -> None:
    """Start an interactive terminal chat loop."""
    service = build_chat_service()
    print(f"Northstar Knowledge Assistant (session: {session_id})")
    print("Type 'exit' or 'quit' to stop, or '/reset' to clear session history.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if question == "/reset":
            service.reset_session(session_id)
            print("Session history cleared.\n")
            continue

        response = service.ask(question=question, conversation_id=session_id)
        print(f"\nAssistant: {response['answer']}")
        if response["sources"]:
            cited = ", ".join(f"{s['title']} ({s['section']})" for s in response["sources"])
            print(f"Sources: {cited}")
        if response["tool_calls"]:
            print(f"Tools used: {', '.join(response['tool_calls'])}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Northstar Employee Knowledge Assistant CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("ingest", help="Load, chunk, and index the knowledge base.")

    chat_parser = subparsers.add_parser("chat", help="Start an interactive chat session.")
    chat_parser.add_argument("--session", default="cli-default", help="Conversation session ID.")

    args = parser.parse_args()
    if args.command == "ingest":
        count = ingest_knowledge_base()
        print(f"Ingested {count} chunks into the vector store.")
    elif args.command == "chat":
        run_chat(args.session)


if __name__ == "__main__":
    main()
