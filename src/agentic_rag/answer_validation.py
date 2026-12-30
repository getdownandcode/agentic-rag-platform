"""Shared validation and provenance rules for model-generated, grounded answers."""

from __future__ import annotations

from typing import Any, Literal, TypedDict

from agentic_rag.citation_markers import has_citation_reference
from agentic_rag.claim_safety import has_new_uncited_number
from agentic_rag.models import DraftAnswer
from agentic_rag.numeric_grounding import contains_currency
from agentic_rag.providers import FallbackProvider, LLMProvider


class ModelProvenance(TypedDict):
    answer_mode: Literal["llm"]
    answer_provider: str
    answer_model: str


def parse_live_draft(raw: Any) -> DraftAnswer:
    """Do not let the offline draft model fill missing live answer text or citation fields."""
    if (
        not isinstance(raw, dict)
        or not isinstance(raw.get("answer"), str)
        or not raw["answer"].strip()
        or not isinstance(raw.get("citations"), list)
        or not isinstance(raw.get("abstained"), bool)
    ):
        raise ValueError("Expected a nonempty model answer, citations list, and abstention flag")
    return DraftAnswer.model_validate(raw, strict=True)


def is_uncited_abstention(draft: DraftAnswer, *, supplied_context: str = "") -> bool:
    """Abstentions may reference the request but cannot invent uncited quantities."""
    return (
        draft.abstained
        and not draft.citations
        and not has_citation_reference(draft.answer)
        and not contains_currency(draft.answer)
        and not has_new_uncited_number(draft.answer, supplied_context)
    )


def model_provenance(provider: LLMProvider) -> ModelProvenance:
    """Use the provider that actually produced the validated generation."""
    return {
        "answer_mode": "llm",
        "answer_provider": provider.name,
        "answer_model": getattr(provider, "last_model", None) or provider.model,
    }


async def advance_after_unverified(provider: LLMProvider | None) -> bool:
    """Try the next live account regardless of whether local source fallback is enabled."""
    return isinstance(provider, FallbackProvider) and await provider.reject_current_response()
