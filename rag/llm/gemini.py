import os

from google import genai
from google.genai import types

from custom_logger import get_logger_no_request
from rag.llm.base import BaseLLM

logger = get_logger_no_request(__name__)


class GeminiLLM(BaseLLM):
    """Chat completion via Google Gemini API. Requires GEMINI_API_KEY."""

    def __init__(self, model_name: str = "gemini-2.0-flash"):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY env var is required for Gemini LLM")
        self._client = genai.Client(api_key=api_key)
        self._model = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                ),
            )
            return response.text
        except Exception as e:
            logger.exception("Gemini generate failed: %s", e)
            raise
