import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from custom_logger import get_logger_no_request
from rag.llm.base import BaseLLM

logger = get_logger_no_request(__name__)


class HuggingFaceLLM(BaseLLM):
    """Local LLM via HuggingFace ``transformers``.

    Default model: ``THUDM/glm-4-9b-chat`` (9 B params, single-GPU).
    Set ``LLM_MODEL`` env var to any causal-LM on the Hub, e.g.
    ``THUDM/glm-edge-1.5b-chat`` for lighter testing or ``zai-org/GLM-5``
    if you have multi-GPU capacity.
    """

    def __init__(self, model_name: str = "THUDM/glm-4-9b-chat", **kwargs):
        logger.info("Loading HuggingFace LLM: %s (this may take a while)", model_name)
        self._model_name = model_name

        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True,
        )

        torch_dtype = kwargs.get("torch_dtype", torch.float16)
        device_map = kwargs.get("device_map", "auto")

        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            device_map=device_map,
        )
        logger.info("HuggingFace LLM ready: %s", model_name)

    # ------------------------------------------------------------------

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        try:
            prompt_text = self._build_prompt(system_prompt, user_prompt)
            inputs = self._tokenizer(prompt_text, return_tensors="pt")
            input_len = inputs["input_ids"].shape[-1]

            device = next(self._model.parameters()).device
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                output_ids = self._model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                )

            response = self._tokenizer.decode(
                output_ids[0][input_len:], skip_special_tokens=True,
            ).strip()
            return response
        except Exception as e:
            logger.exception("HuggingFace LLM generate failed: %s", e)
            raise

    # ------------------------------------------------------------------

    def _build_prompt(self, system_prompt: str, user_prompt: str) -> str:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        try:
            return self._tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False,
            )
        except Exception:
            return f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"
