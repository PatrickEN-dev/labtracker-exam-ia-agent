"""Factory for the optional LLMJudge.

Returns None (with a warning) when no API key is configured so callers don't
need to duplicate the configuration check.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.config import get_settings
from src.utils.logging import logger

if TYPE_CHECKING:
    from src.llm.judge import LLMJudge


def create_llm_judge() -> "LLMJudge | None":
    from src.llm.judge import LLMJudge

    settings = get_settings()
    if not settings.openai_api_key:
        logger.warning("[LLM Judge] no OPENAI_API_KEY set — skipping")
        return None
    return LLMJudge(
        api_key=settings.openai_api_key,
        model=settings.llm_judge_model,
        base_url=settings.llm_judge_base_url or None,
    )
