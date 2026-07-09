import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rag_demo.chunker import chunk_text
from rag_demo.embeddings import build_embedder
from rag_demo.pipeline import RAGPipeline
from rag_demo.generator import Generator

DATA_DIR = Path(__file__).resolve().parent / "data" / "docs"
EMBEDDERS = {"BM25 (lexical, offline)": "bm25", "TF-IDF (offline)": "tfidf",
             "Sentence-Transformers (semantic)": "sentence-transformers"}


@st.cache_resource
def load_chunks():
    chunks = []
    for f in sorted(DATA_DIR.glob("*.txt")):
        chunks.extend(chunk_text(f.read_text(encoding="utf-8"), doc_id=f.name))
    return chunks


def build_pipeline(mode, top_k):
    embedder = build_embedder(mode)
    pipe = RAGPipeline(embedder=embedder, top_k=top_k, generator=Generator())
    pipe.index_chunks(load_chunks())
    return pipe


st.set_page_config(page_title="RAG Demo", page_icon="🔎")
st.title("🔎 RAG Demo")
st.caption(
    "Retrieval-Augmented Generation over the built-in corpus. Ask a question and "
    "see the retrieved source passages. Set OPENAI_API_KEY in the environment for "
    "real generated answers (otherwise the retrieved context is shown)."
)

with st.sidebar:
    st.header("Settings")
    mode_label = st.selectbox("Retriever", list(EMBEDDERS), index=0)
    top_k = st.slider("Retrieved chunks (top_k)", 1, 8, 3)
    st.write(f"Indexed chunks: **{len(load_chunks())}** from `{DATA_DIR.name}/`")

pipe_key = (EMBEDDERS[mode_label], top_k)
if st.session_state.get("pipe_key") != pipe_key:
    with st.spinner("Indexing documents…"):
        try:
            st.session_state["pipeline"] = build_pipeline(*pipe_key)
            st.session_state["pipe_key"] = pipe_key
        except Exception as exc:  # optional dep (sentence-transformers) missing
            st.session_state["pipeline"] = None
            st.session_state["pipe_key"] = pipe_key
            st.error(
                f"Could not build the '{mode_label}' retriever: {exc}\n\n"
                "For Sentence-Transformers, run: `pip install sentence-transformers`"
            )

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            for score, payload in msg["sources"]:
                with st.expander(f"{payload['doc_id']}  ·  score {score:.3f}"):
                    st.write(payload["text"])

if prompt := st.chat_input("Ask a question about the documents…"):
    pipe = st.session_state.get("pipeline")
    if pipe is None:
        st.warning("Retriever unavailable — check the sidebar error above.")
    else:
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving…"):
                result = pipe.ask(prompt)
            st.markdown(result["answer"])
            for score, payload in result["sources"]:
                with st.expander(f"{payload['doc_id']}  ·  score {score:.3f}"):
                    st.write(payload["text"])
            st.session_state["messages"].append({
                "role": "assistant",
                "content": result["answer"],
                "sources": result["sources"],
            })
