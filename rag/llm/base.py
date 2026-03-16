from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """Provider-agnostic interface for large language models."""

    @abstractmethod
    def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a text response given system instructions and a user prompt."""
        ...
