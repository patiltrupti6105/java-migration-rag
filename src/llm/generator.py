import os

from google import genai

from llm.prompt import build_prompt


class GeminiGenerator:
    """Ask Gemini to answer using the documentation supplied in the prompt."""

    def __init__(self) -> None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set the GEMINI_API_KEY environment variable before chatting.")
        self.client = genai.Client(api_key=api_key)
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

    def answer(
        self,
        question: str,
        retrieved_documents: list[dict],
        history: list[dict] | None = None,
    ) -> str:
        response = self.client.models.generate_content(
            model=self.model_name,
            contents=build_prompt(question, retrieved_documents, history),
        )
        return response.text or "The model returned an empty response."
