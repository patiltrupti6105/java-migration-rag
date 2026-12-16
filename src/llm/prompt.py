def build_prompt(
    question: str,
    retrieved_documents: list[dict],
    history: list[dict] | None = None,
) -> str:
    """Build a grounded prompt with recent conversation context."""
    sources = []
    for index, item in enumerate(retrieved_documents, start=1):
        source = item["metadata"].get("source", "unknown source")
        sources.append(f"[Source {index}: {source}]\n{item['content']}")

    context = "\n\n".join(sources) or "No documentation was retrieved."
    history_lines = []
    for message in (history or [])[-6:]:
        if not isinstance(message, dict):
            continue
        role = message.get("role")
        content = message.get("content")
        if role in {"user", "assistant"} and isinstance(content, str) and content.strip():
            history_lines.append(f"{role.title()}: {content}")
    conversation = "\n".join(history_lines) or "No previous messages."

    return f"""You are a Java 8 to Java 17 migration assistant.
Answer using the documentation below. If it does not contain enough information,
say what is missing instead of guessing. Explain suggestions clearly and include
updated code only when it can be supported by the documentation. Cite sources
using their labels, such as [Source 1]. Use conversation history to understand
follow-up questions, but treat the documentation as the evidence for your answer.

Recent conversation:
{conversation}

Documentation:
{context}

User question:
{question}
"""
