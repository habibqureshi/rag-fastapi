import os

from openai import OpenAI

from custom_logger import get_logger_no_request
from rag.llm.base import BaseLLM

logger = get_logger_no_request(__name__)


class OpenAILLM(BaseLLM):
    """Chat completion via OpenAI API. Requires OPENAI_API_KEY."""

    def __init__(self, model_name: str = "gpt-4o-mini"):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY env var is required for OpenAI LLM")
        self._client = OpenAI(api_key=api_key)
        self._model = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.exception("OpenAI generate failed: %s", e)
            raise
