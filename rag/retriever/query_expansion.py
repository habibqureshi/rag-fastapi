"""
LLM-based query expansion.

Generates N alternative phrasings of the user's query to improve recall
by covering vocabulary gaps between user language and indexed content.
"""

from custom_logger import get_logger_no_request
from rag.llm.base import BaseLLM

logger = get_logger_no_request(__name__)

_EXPANSION_SYSTEM = (
    "You are a search query expansion assistant. Given a user query, "
    "generate {n} alternative phrasings that capture the same intent "
    "but use different vocabulary, terminology, or phrasing styles.\n\n"
    "Rules:\n"
    "- Each alternative must be a complete, standalone search query\n"
    "- Use different vocabulary and phrasing from the original\n"
    "- Include both technical and casual phrasings\n"
    "- Return ONLY the alternatives, one per line, numbered 1 to {n}\n"
    "- Do NOT include any other text or explanation"
)


def expand_query(query: str, llm: BaseLLM, n: int = 3) -> list[str]:
    """Return up to *n* alternative phrasings of *query*."""
    try:
        logger.info("expand_query n=%d for: %s", n, query[:80])
        system = _EXPANSION_SYSTEM.format(n=n)
        raw = llm.generate(system_prompt=system, user_prompt=f"Original query: {query}")

        expansions: list[str] = []
        for line in raw.strip().splitlines():
            cleaned = line.strip().lstrip("0123456789.-) ").strip()
            if cleaned:
                expansions.append(cleaned)

        expansions = expansions[:n]
        logger.info("expand_query produced %d expansions", len(expansions))
        return expansions
    except Exception as e:
        logger.exception("expand_query failed, returning empty list: %s", e)
        return []
