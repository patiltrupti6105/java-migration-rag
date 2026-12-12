from embeddings.embedding_manager import EmbeddingManager
from vectorstore.chroma_store import ChromaStore


class VectorRetriever:
    """Find documentation chunks whose meaning is close to the user's question."""

    def __init__(self, store: ChromaStore, embeddings: EmbeddingManager) -> None:
        self.store = store
        self.embeddings = embeddings

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        query_embedding = self.embeddings.embed([query])[0]
        return self.store.search(query_embedding, top_k=top_k)
