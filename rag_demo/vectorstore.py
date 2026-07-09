import numpy as np


class VectorStore:
    def __init__(self, normalize=True):
        self.vectors = None
        self.payloads = []
        self.normalize = normalize

    def add(self, vectors, payloads):
        self.vectors = vectors.astype("float32")
        self.payloads = payloads

    def search(self, query_vec, top_k=3):
        q = query_vec.astype("float64")
        if self.normalize:
            qn = q / (np.linalg.norm(q) + 1e-9)
            norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            base = self.vectors.astype("float64") / norms
        else:
            qn = q
            base = self.vectors.astype("float64")
        with np.errstate(all="ignore"):
            sims = base @ qn
        k = min(top_k, len(self.payloads))
        idx = np.argsort(-sims)[:k]
        return [(float(sims[i]), self.payloads[i]) for i in idx]
