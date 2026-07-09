import os
from pathlib import Path

from .chunker import chunk_text
from .embeddings import build_embedder
from .generator import Generator
from .retriever import Retriever
from .vectorstore import VectorStore


class RAGPipeline:
    def __init__(self, embedder=None, top_k=3, generator=None):
        self.embedder = embedder or build_embedder("bm25")
        self.store = VectorStore(normalize=getattr(self.embedder, "normalize", True))
        self.retriever = Retriever(self.embedder, self.store, top_k)
        self.generator = generator or Generator()

    def index_directory(self, path):
        path = Path(path)
        chunks = []
        for f in sorted(path.glob("*.txt")):
            text = f.read_text(encoding="utf-8")
            chunks.extend(chunk_text(text, doc_id=f.name))
        self.index_chunks(chunks)
        return chunks

    def index_chunks(self, chunks):
        self.embedder.fit([c.text for c in chunks])
        vectors = self.embedder.embed([c.text for c in chunks])
        payloads = [{"doc_id": c.doc_id, "text": c.text} for c in chunks]
        self.store.add(vectors, payloads)

    def ask(self, question):
        results = self.retriever.retrieve(question)
        contexts = [p["text"] for _, p in results]
        answer = self.generator.generate(question, contexts)
        return {"question": question, "answer": answer, "sources": results}
