from __future__ import annotations

try:
    from .rag_engine import build_default_rag
except ImportError:
    from rag_engine import build_default_rag


def run_cli() -> None:
    rag = build_default_rag()
    print("Crafts Stationary World - Phase 8 RAG Assistant")
    print("Type 'exit' to quit.\n")

    while True:
        user_query = input("You: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("Assistant: Allah Hafiz! Reach out anytime for wholesale stationery support.")
            break
        if not user_query:
            print("Assistant: Please type your question.")
            continue

        result = rag.answer(user_query, top_k=4)
        print("Assistant:")
        print(result["answer"])
        print()


if __name__ == "__main__":
    run_cli()
