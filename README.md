# RAG Demo

A minimal, dependency-light **Retrieval-Augmented Generation** example that runs
end-to-end with no API keys. It implements the full pipeline from scratch:

```
Documents -> Chunking -> Embedding -> Vector Store -> Retrieval -> Generation
```

## What's inside

| Module | Responsibility |
|--------|----------------|
| `rag_demo/chunker.py` | Splits documents into overlapping text chunks |
| `rag_demo/embeddings.py` | BM25 lexical retriever (default), TF-IDF, and dense `sentence-transformers` / OpenAI embeddings |
| `rag_demo/vectorstore.py` | In-memory vector store with cosine-similarity search |
| `rag_demo/retriever.py` | Top-k retrieval over the store |
| `rag_demo/generator.py` | Answer synthesis (template fallback, OpenAI when key present) |
| `rag_demo/pipeline.py` | Wires the stages together |

## Setup

```bash
cd rag-demo
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run (offline, no key needed)

The default retriever is BM25 (lexical), which needs no model download and runs
fully offline:

```bash
python -m rag_demo.cli "What is chunking in RAG?"
python -m rag_demo.cli "How does self-attention work?"
```

Without an `OPENAI_API_KEY`, the generator prints the retrieved context so you
can see that retrieval is working. Set a key to get real generated answers:

```bash
export OPENAI_API_KEY=sk-...
python -m rag_demo.cli "Why use hybrid search?" --embedder openai
```

## Swap in better embeddings

```bash
pip install sentence-transformers
python -m rag_demo.cli "What are positional encodings?" --embedder sentence-transformers
```

The same `RAGPipeline` works with any embedder; retrieval and generation stay
identical because they depend only on the `build_embedder` interface.

## Visual interface (Streamlit)

```bash
pip install streamlit
streamlit run app.py
```

Open the printed local URL (default `http://localhost:8501`). Use the sidebar to
pick the retriever (BM25, TF-IDF, or Sentence-Transformers) and the number of
retrieved chunks (`top_k`), then type a question to see the answer alongside the
retrieved source passages with their similarity scores.

> Core scope: the UI uses the built-in corpus. Real LLM answers and the OpenAI
> embedder require `OPENAI_API_KEY` and are available via the CLI
> (`python -m rag_demo.cli --embedder openai`).
