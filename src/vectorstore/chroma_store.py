from pathlib import Path
import hashlib

import chromadb
from langchain_core.documents import Document


class ChromaStore:
    """A small persistent Chroma collection for Java documentation chunks."""

    def __init__(self, directory: str | Path, collection_name: str = "java_migration_docs") -> None:
        self.client = chromadb.PersistentClient(path=str(directory))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, documents: list[Document], embeddings: list[list[float]]) -> None:
        if len(documents) != len(embeddings):
            raise ValueError("Each document must have exactly one embedding.")

        ids = []
        metadatas = []
        for document in documents:
            source = str(document.metadata.get("source", "unknown"))
            stable_id = hashlib.sha256(
                (source + "\n" + document.page_content).encode("utf-8")
            ).hexdigest()
            ids.append(stable_id)
            # Chroma metadata values must be simple strings, numbers, or booleans.
            metadatas.append({key: str(value) for key, value in document.metadata.items()})

        self.collection.upsert(
            ids=ids,
            documents=[document.page_content for document in documents],
            metadatas=metadatas,
            embeddings=embeddings,
        )

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        matches = []
        for doc_id, content, metadata, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            matches.append({"id": doc_id, "content": content, "metadata": metadata, "distance": distance})
        return matches

    def get_all_documents(self) -> list[dict]:
        """Return all indexed chunks so keyword search can build its index."""
        result = self.collection.get(include=["documents", "metadatas"])
        documents = []
        for doc_id, content, metadata in zip(
            result["ids"], result["documents"], result["metadatas"]
        ):
            documents.append({"id": doc_id, "content": content, "metadata": metadata})
        return documents
