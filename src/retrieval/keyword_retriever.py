import re

from rank_bm25 import BM25Okapi

from vectorstore.chroma_store import ChromaStore


def tokenize(text: str) -> list[str]:
    """Split text into lowercase words while keeping Java names searchable."""
    tokens = []
    for term in re.findall(r"[a-zA-Z0-9_$]+(?:[.-][a-zA-Z0-9_$]+)*", text.lower()):
        tokens.append(term)
        # Also index the parts, so a search for "javax" can match "javax.xml.bind".
        tokens.extend(part for part in re.split(r"[.-]", term) if part != term)
    return tokens


class KeywordRetriever:
    """Rank chunks by matching important words and Java identifiers."""

    def __init__(self, store: ChromaStore) -> None:
        self.documents = store.get_all_documents()
        tokenized_documents = [tokenize(document["content"]) for document in self.documents]
        self.index = BM25Okapi(tokenized_documents)

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        query_tokens = tokenize(query)
        scores = self.index.get_scores(query_tokens)
        ranked_indexes = sorted(
            range(len(self.documents)),
            key=lambda index: scores[index],
            reverse=True,
        )[:top_k]

        results = []
        for index in ranked_indexes:
            document = dict(self.documents[index])
            document["bm25_score"] = float(scores[index])
            results.append(document)
        return results
