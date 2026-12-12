from retrieval.keyword_retriever import KeywordRetriever
from retrieval.vector_retriever import VectorRetriever


class HybridRetriever:
    """Combine semantic and keyword rankings with Reciprocal Rank Fusion."""

    def __init__(
        self,
        vector_retriever: VectorRetriever,
        keyword_retriever: KeywordRetriever,
        rank_constant: int = 60,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.keyword_retriever = keyword_retriever
        self.rank_constant = rank_constant

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        vector_results = self.vector_retriever.retrieve(query, top_k=top_k)
        keyword_results = self.keyword_retriever.retrieve(query, top_k=top_k)

        fused_documents = {}
        for ranked_results in (vector_results, keyword_results):
            for rank, document in enumerate(ranked_results, start=1):
                doc_id = document["id"]
                if doc_id not in fused_documents:
                    fused_documents[doc_id] = dict(document, rrf_score=0.0)
                fused_documents[doc_id]["rrf_score"] += 1 / (self.rank_constant + rank)

        return sorted(
            fused_documents.values(),
            key=lambda document: document["rrf_score"],
            reverse=True,
        )[:top_k]
