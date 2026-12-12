def build_prompt(question: str, retrieved_documents: list[dict]) -> str:
    """Build a grounded prompt and label each retrieved source."""
    sources = []
    for index, item in enumerate(retrieved_documents, start=1):
        source = item["metadata"].get("source", "unknown source")
        sources.append(f"[Source {index}: {source}]\n{item['content']}")

    context = "\n\n".join(sources) or "No documentation was retrieved."
    return f"""You are a Java 8 to Java 17 migration assistant.
Answer using the documentation below. If it does not contain enough information,
say what is missing instead of guessing. Explain suggestions clearly and include
updated code only when it can be supported by the documentation. Cite sources
using their labels, such as [Source 1].

Documentation:
{context}

User question:
{question}
"""
