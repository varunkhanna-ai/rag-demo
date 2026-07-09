from pathlib import Path

from .embeddings import build_embedder
from .generator import Generator
from .pipeline import RAGPipeline

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "docs"


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Minimal RAG demo")
    parser.add_argument("question", nargs="?", default="What is chunking in RAG?")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--embedder",
        choices=["bm25", "tfidf", "sentence-transformers", "openai"],
        default="bm25",
    )
    parser.add_argument("--model", default="gpt-4o-mini")
    args = parser.parse_args()

    pipe = RAGPipeline(
        embedder=build_embedder(mode=args.embedder),
        top_k=args.top_k,
        generator=Generator(model=args.model),
    )
    print("Indexing documents...")
    chunks = pipe.index_directory(DATA_DIR)
    print(f"Indexed {len(chunks)} chunks from {len(set(c.doc_id for c in chunks))} docs.\n")

    result = pipe.ask(args.question)

    print("=" * 60)
    print("QUESTION:", result["question"])
    print("=" * 60)
    print("\nRETRIEVED CONTEXT:")
    for score, p in result["sources"]:
        print(f"  (score={score:.3f}, doc={p['doc_id']}) {p['text'][:120]}...")
    print("\nANSWER:")
    print(result["answer"])


if __name__ == "__main__":
    main()
