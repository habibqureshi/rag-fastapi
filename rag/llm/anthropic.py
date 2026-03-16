import os

import anthropic

from custom_logger import get_logger_no_request
from rag.llm.base import BaseLLM

logger = get_logger_no_request(__name__)


class AnthropicLLM(BaseLLM):
    """Chat completion via Anthropic API. Requires ANTHROPIC_API_KEY."""

    def __init__(self, model_name: str = "claude-sonnet-4-20250514"):
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY env var is required for Anthropic LLM")
        self._client = anthropic.Anthropic(api_key=api_key)
        self._model = model_name

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.exception("Anthropic generate failed: %s", e)
            raise
