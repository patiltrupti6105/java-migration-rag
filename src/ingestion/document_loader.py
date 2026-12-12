from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document


SUPPORTED_TEXT_SUFFIXES = {".md", ".txt"}


def load_documents(directory: str | Path) -> list[Document]:
    """Load Markdown, text, and PDF files from a folder and its subfolders."""
    document_directory = Path(directory)
    if not document_directory.exists():
        raise FileNotFoundError(f"Document folder does not exist: {document_directory}")

    documents: list[Document] = []
    files = sorted(
        file for file in document_directory.rglob("*")
        if file.is_file() and (file.suffix.lower() in SUPPORTED_TEXT_SUFFIXES or file.suffix.lower() == ".pdf")
    )

    for file in files:
        if file.suffix.lower() == ".pdf":
            loaded = PyMuPDFLoader(str(file)).load()
            for page in loaded:
                page.metadata["source"] = str(file)
            documents.extend(loaded)
        else:
            documents.append(
                Document(
                    page_content=file.read_text(encoding="utf-8"),
                    metadata={"source": str(file)},
                )
            )

    if not documents:
        raise ValueError(f"No .md, .txt, or .pdf documents found in {document_directory}")
    return documents
