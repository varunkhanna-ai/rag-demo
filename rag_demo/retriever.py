class Retriever:
    def __init__(self, embedder, store, top_k=3):
        self.embedder = embedder
        self.store = store
        self.top_k = top_k

    def retrieve(self, query):
        (vec,) = self.embedder.embed([query])
        return self.store.search(vec, self.top_k)
