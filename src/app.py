import argparse
from pathlib import Path

import gradio as gr

from chatbot.chat_service import ChatService
from embeddings.embedding_manager import EmbeddingManager
from ingestion.document_loader import load_documents
from ingestion.text_splitter import split_documents
from llm.generator import GeminiGenerator
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.keyword_retriever import KeywordRetriever
from retrieval.reranker import CrossEncoderReranker
from retrieval.vector_retriever import VectorRetriever
from vectorstore.chroma_store import ChromaStore


ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = ROOT / "data" / "documents"
VECTOR_STORE_DIR = ROOT / "data" / "vector_store"


def main() -> None:
    parser = argparse.ArgumentParser(description="Java 8 to Java 17 migration assistant")
    parser.add_argument("--ingest", action="store_true", help="Load and index documents, then exit")
    args = parser.parse_args()

    embeddings = EmbeddingManager()
    store = ChromaStore(VECTOR_STORE_DIR)

    if args.ingest:
        documents = load_documents(DOCUMENTS_DIR)
        chunks = split_documents(documents)
        store.add_documents(chunks, embeddings.embed([chunk.page_content for chunk in chunks]))
        print(f"Indexed {len(chunks)} chunks from {len(documents)} documents.")
        return

    if store.collection.count() == 0:
        raise SystemExit("No documents are indexed. Run: python src/app.py --ingest")

    vector_retriever = VectorRetriever(store, embeddings)
    keyword_retriever = KeywordRetriever(store)
    hybrid_retriever = HybridRetriever(vector_retriever, keyword_retriever)
    reranker = CrossEncoderReranker()
    service = ChatService(hybrid_retriever, reranker, GeminiGenerator())

    def respond(message: str, history: list[dict]) -> str:
        try:
            return service.answer(message, history)
        except Exception as error:
            return f"Could not generate an answer: {error}"

    chat = gr.ChatInterface(
        fn=respond,
        title="Java Migration Assistant",
        description="Ask about Java 8 to Java 17 migration, or paste an individual Java code snippet.",
        textbox=gr.Textbox(
    lines=6,
    placeholder="Ask a migration question or paste Java code...",
    submit_btn="Send",
    stop_btn="Stop",
),
        examples=[
            "What changed when migrating from Java 8 to Java 17?",
            "Why can reflection into JDK internals fail on Java 17?",
        ],
    )
    chat.launch()


if __name__ == "__main__":
    main()
