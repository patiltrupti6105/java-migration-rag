import argparse
from pathlib import Path

from chatbot.chat_service import ChatService
from embeddings.embedding_manager import EmbeddingManager
from ingestion.document_loader import load_documents
from ingestion.text_splitter import split_documents
from llm.generator import GeminiGenerator
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.keyword_retriever import KeywordRetriever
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
    service = ChatService(hybrid_retriever, GeminiGenerator())
    print("Java Migration Assistant. Type 'exit' to stop.")
    while True:
        question = input("\nYou: ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if question:
            try:
                print("\nAssistant:", service.answer(question))
            except Exception as error:
                print(f"\nCould not generate an answer: {error}")


if __name__ == "__main__":
    main()
