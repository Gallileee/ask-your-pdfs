"""Ask questions about the indexed PDFs.

    python ask.py "What is Self-RAG?"     # one question
    python ask.py                          # interactive mode; "+ and why?" follows up on the last answer
    python ask.py -k 8 --show-context "..."  # more excerpts, print what was retrieved
"""

import argparse
import sys

from rag.answer import Answer, ask


def answer_one(question: str, k: int, show_context: bool, ask_anyway: bool = False, earlier: list[Answer] | None = None) -> Answer:
    """Print the answer, and return it."""
    result = ask(question, k, ask_anyway, earlier)
    if result.question != question:
        print(f"\nSearched for: {result.question}")
    if result.failed:
        print(f"\nThe LLM gave no answer: {result.failed}\nThis is what was found in the documents:\n")
        for h in result.hits:
            print(f"{h.citation}\n{h.text}\n")
        return result
    print(f"\n{result.text}\n")
    if result.held_back:
        print(f"The LLM wasn't asked: {result.held_back}.")
    if result.unsupported_citations:
        print("Warning: citations not among retrieved excerpts:", ", ".join(result.unsupported_citations))
    if show_context:
        print("Retrieved excerpts:")
        for h in result.hits:
            relevance = "" if h.relevance is None else f"  relevance {h.relevance:.1f}"
            print(f"  similarity {h.similarity:.2f}{relevance}  {h.citation}  {h.text[:100]}...")
        print()
    return result


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Ask questions about your PDFs (RAG).")
    parser.add_argument("question", nargs="*", help="question; omit for interactive mode")
    parser.add_argument("-k", type=int, default=None, help="number of chunks to retrieve (default: TOP_K)")
    parser.add_argument("--show-context", action="store_true", help="print the retrieved chunks and scores")
    parser.add_argument("--ask-anyway", action="store_true", help="ask the LLM even if no excerpt seems to be about the question")
    args = parser.parse_args()

    from rag import config

    k = args.k or config.TOP_K
    if args.question:
        result = answer_one(" ".join(args.question), k, args.show_context, args.ask_anyway)
        if result.held_back:
            print("Check the spelling, or add --ask-anyway.")
        if result.failed:
            sys.exit(1)
        return

    print("Ask a question about the PDFs (empty line or Ctrl+C to quit).")
    print("Start it with + if it follows up on the last answer: + and how long does BERT take?")
    conversation: list[Answer] = []
    try:
        while question := input("\n> ").strip():
            if not question.startswith("+"):
                conversation = []
            if not (question := question.lstrip("+ ")):
                continue
            result = answer_one(question, k, args.show_context, args.ask_anyway, conversation)
            if result.held_back:
                if input("Ask it anyway? [y/N] ").strip().lower() in ("y", "yes"):
                    result = answer_one(result.question, k, args.show_context, ask_anyway=True)
            conversation.append(result)
    except (KeyboardInterrupt, EOFError):
        pass


if __name__ == "__main__":
    main()
