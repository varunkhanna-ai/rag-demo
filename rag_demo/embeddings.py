import math
import re
from collections import Counter

import numpy as np

STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "of", "to", "in",
    "on", "at", "by", "for", "with", "as", "is", "are", "was", "were", "be", "been",
    "being", "it", "this", "that", "these", "those", "what", "which", "who", "whom",
    "how", "why", "when", "where", "from", "into", "than", "so", "not", "no", "do",
    "does", "did", "can", "could", "should", "would", "will", "may", "might", "must",
    "they", "them", "their", "you", "your", "we", "our", "i", "he", "she", "his",
    "her", "its", "one", "two", "three", "up", "down", "out", "about", "over",
}


def _stem(word):
    if len(word) <= 4:
        return word
    for suffix, repl in (("ies", "y"), ("ing", ""), ("es", ""), ("ed", ""), ("s", "")):
        if word.endswith(suffix):
            return word[: -len(suffix)] + repl
    return word


def tokenize(text):
    return [_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class TfidfEmbedder:
    normalize = True

    def __init__(self, model_name=None):
        self._vocab = None
        self._idf = None

    def fit(self, texts):
        docs = [tokenize(t) for t in texts]
        df = Counter()
        for d in docs:
            for term in set(d):
                df[term] += 1
        n = len(docs)
        self._vocab = {t: i for i, t in enumerate(sorted(df))}
        self._idf = np.array(
            [math.log((n + 1) / (df[t] + 1)) + 1 for t in self._vocab]
        )

    def _vector(self, text):
        counts = Counter(tokenize(text))
        vec = np.zeros(len(self._vocab))
        for term, c in counts.items():
            if term in self._vocab:
                vec[self._vocab[term]] = c
        tf = vec / (vec.sum() + 1e-9)
        return tf * self._idf

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return np.stack([self._vector(t) for t in texts]).astype("float32")


class Bm25Embedder:
    normalize = False
    k1 = 1.5
    b = 0.75

    def __init__(self, model_name=None):
        self._vocab = None
        self._idf = None
        self._avgdl = 0.0

    def fit(self, texts):
        docs = [tokenize(t) for t in texts]
        df = Counter()
        for d in docs:
            for term in set(d):
                df[term] += 1
        n = len(docs)
        self._avgdl = sum(len(d) for d in docs) / max(1, n)
        self._vocab = {t: i for i, t in enumerate(sorted(df))}
        self._idf = {
            t: math.log((n - df[t] + 0.5) / (df[t] + 0.5)) + 1 for t in self._vocab
        }

    def _vector(self, text):
        terms = tokenize(text)
        dl = len(terms)
        counts = Counter(terms)
        vec = np.zeros(len(self._vocab))
        for term, f in counts.items():
            if term in self._vocab:
                idf = self._idf[term]
                denom = f + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                vec[self._vocab[term]] = idf * (f * (self.k1 + 1)) / denom
        return vec

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        return np.stack([self._vector(t) for t in texts]).astype("float32")


class DenseEmbedder:
    normalize = True

    def __init__(self, mode="sentence-transformers", model_name=None):
        self.mode = mode
        self.model_name = model_name
        if mode == "sentence-transformers":
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(model_name or "all-MiniLM-L6-v2")
        elif mode == "openai":
            from openai import OpenAI

            self._client = OpenAI()
            self.model_name = model_name or "text-embedding-3-small"
        else:
            raise ValueError(f"unknown dense mode {mode}")

    def fit(self, texts):
        return

    def embed(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        if self.mode == "sentence-transformers":
            return np.asarray(
                self._st.encode(texts, normalize_embeddings=True)
            ).astype("float32")
        out = self._client.embeddings.create(model=self.model_name, input=texts)
        return np.asarray([d.embedding for d in out.data]).astype("float32")


def build_embedder(mode="bm25", model_name=None):
    if mode == "bm25":
        return Bm25Embedder()
    if mode == "tfidf":
        return TfidfEmbedder()
    return DenseEmbedder(mode=mode, model_name=model_name)
