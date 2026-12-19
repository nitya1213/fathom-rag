"""!
@file reasoning.py
@brief Question decomposition for controlled multi-step retrieval.
@details
Only *sub-questions* and *evidence summaries* are surfaced to the user - never hidden
chain-of-thought.
@author nitya
"""

from __future__ import annotations

from app.agents.query_analysis import analyze_question
from app.core.logging import get_logger
from app.generation.llm_provider import LLMProvider
from app.generation.prompts import DECOMPOSE_PROMPT

logger = get_logger(__name__)


def decompose_question(question: str, llm: LLMProvider | None = None, max_parts: int = 4) -> list[str]:
    """!
    @brief Split a complex question into focused retrieval sub-questions (deterministic first, LLM optional).
    @details Uses the rule-based analysis when it finds several aspects; otherwise asks the LLM (if
    any) for 1..max_parts sub-questions. LLM errors are logged and ignored.
    @param question The user's question.
    @param llm Optional LLM used when the rules find a single aspect.
    @param max_parts Maximum number of sub-questions.
    @return The sub-questions, or [question] when it cannot or need not be split.
    """
    q = question.strip()
    analysis = analyze_question(q)
    if analysis.multi_aspect:
        return analysis.sub_questions[:max_parts]
    if llm is not None:
        try:
            data = llm.generate_json(
                [{"role": "user", "content": DECOMPOSE_PROMPT.format(question=q, max_parts=max_parts)}],
                temperature=0.0,
                max_tokens=200,
            )
            subs = [str(s).strip() for s in data.get("sub_questions", []) if str(s).strip()]
            if 1 <= len(subs) <= max_parts:
                return subs
        except Exception as exc:
            logger.warning("LLM decomposition failed", extra={"data": {"error": str(exc)}})
    return [q]
