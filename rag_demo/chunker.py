import re
from dataclasses import dataclass


@dataclass
class Chunk:
    doc_id: str
    text: str
    start: int
    end: int


def chunk_text(text, doc_id, chunk_size=400, overlap=80):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks = []
    current = ""
    start = 0
    for sent in sentences:
        if len(current) + len(sent) + 1 <= chunk_size:
            current = f"{current} {sent}".strip() if current else sent
            continue
        if current:
            chunks.append(Chunk(doc_id, current, start, start + len(current)))
            start = max(0, start + len(current) - overlap)
            current = current[-overlap:] + " " + sent if overlap else sent
        else:
            chunks.append(Chunk(doc_id, sent, start, start + len(sent)))
            start = len(sent)
            current = ""
    if current:
        chunks.append(Chunk(doc_id, current, start, start + len(current)))
    return chunks
