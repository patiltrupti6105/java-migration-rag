from llm.generator import GeminiGenerator
from retrieval.hybrid_retriever import HybridRetriever


class ChatService:
    def __init__(self, retriever: HybridRetriever, generator: GeminiGenerator) -> None:
        self.retriever = retriever
        self.generator = generator

    def answer(self, question: str) -> str:
        documents = self.retriever.retrieve(question)
        return self.generator.answer(question, documents)
