from llm.generator import GeminiGenerator
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.reranker import CrossEncoderReranker


class ChatService:
    CANDIDATE_COUNT = 8
    ANSWER_CONTEXT_COUNT = 4

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: CrossEncoderReranker,
        generator: GeminiGenerator,
    ) -> None:
        self.retriever = retriever
        self.reranker = reranker
        self.generator = generator

    def answer(self, question: str, history: list[dict] | None = None) -> str:
        candidates = self.retriever.retrieve(question, top_k=self.CANDIDATE_COUNT)
        documents = self.reranker.rerank(
            question,
            candidates,
            top_k=self.ANSWER_CONTEXT_COUNT,
        )
        return self.generator.answer(question, documents, history or [])
