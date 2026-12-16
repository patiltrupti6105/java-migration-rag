from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Reorder retrieved chunks by scoring each query-and-chunk pair."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        documents: list[dict],
        top_k: int = 4,
    ) -> list[dict]:
        if not documents:
            return []

        query_document_pairs = [(query, document["content"]) for document in documents]
        scores = self.model.predict(query_document_pairs, show_progress_bar=False)
        scored_documents = []

        for document, score in zip(documents, scores):
            reranked_document = dict(document)
            reranked_document["reranker_score"] = float(score)
            scored_documents.append(reranked_document)

        scored_documents.sort(
            key=lambda document: document["reranker_score"],
            reverse=True,
        )
        return scored_documents[:top_k]
