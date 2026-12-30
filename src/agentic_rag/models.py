"""Pydantic models for API payloads, evidence, planning, and financial data."""

from __future__ import annotations

from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

DocumentIdentifier = Annotated[str, Field(min_length=1, max_length=128)]

CitationKind = Literal["document", "financial", "calculation", "table"]
ToolStatus = Literal["ok", "error", "empty", "skipped"]
PlannerAction = Literal[
    "search_documents",
    "query_financials",
    "compute_margin",
    "answer",
    "abstain",
]


class PreviousQuestionContext(BaseModel):
    """A single previous question supplied as untrusted referential context."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    workspace_id: str = Field(min_length=1, max_length=64)
    document_ids: list[DocumentIdentifier] = Field(max_length=200)


class ConversationTurnContext(BaseModel):
    """A completed conversation turn supplied as untrusted referential context."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    question: str = Field(min_length=1, max_length=1000)
    answer: str | None = Field(default=None, max_length=1500)
    workspace_id: str = Field(min_length=1, max_length=64)
    document_ids: list[DocumentIdentifier] = Field(max_length=200)

    @field_validator("answer", mode="before")
    @classmethod
    def _normalize_optional_answer(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class ChatRequest(BaseModel):
    """Request body accepted by POST /api/chat."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=1, max_length=1000)
    company: str | None = Field(default=None, min_length=1, max_length=200)
    year: int | None = Field(default=None, ge=1900, le=2100)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=64)
    document_ids: list[DocumentIdentifier] | None = Field(default=None, max_length=200)
    previous_context: PreviousQuestionContext | None = None
    conversation_id: str | None = Field(
        default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"
    )
    history: list[ConversationTurnContext] | None = Field(default=None, max_length=12)

    def scoped_history(self, workspace_id: str | None) -> list[ConversationTurnContext]:
        """Only use prior conversation turns matching the exact explicit document scope."""
        if not self.history or workspace_id is None or not self.document_ids:
            return []
        expected_docs = set(self.document_ids)
        return [
            turn
            for turn in self.history
            if turn.workspace_id == workspace_id and set(turn.document_ids) == expected_docs
        ]

    def scoped_previous_question(self, workspace_id: str | None) -> str | None:
        """Only use client context with the same explicit document scope."""
        previous = self.previous_context
        if previous is not None:
            if (
                workspace_id is not None
                and previous.workspace_id == workspace_id
                and self.document_ids
                and set(previous.document_ids) == set(self.document_ids)
            ):
                return previous.question
            return None
        scoped = self.scoped_history(workspace_id)
        return scoped[-1].question if scoped else None

    @field_validator("company", "workspace_id", "conversation_id", mode="before")
    @classmethod
    def _normalize_optional_text(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("year", mode="before")
    @classmethod
    def _normalize_year(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("year must be an integer, not a boolean")
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value


class Citation(BaseModel):
    """Verified citation referencing a retrieved document, financial row, or calculation."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    kind: CitationKind
    title: str = Field(..., min_length=1)
    excerpt: str = Field(..., min_length=1)
    url: str | None = None
    company: str | None = None
    year: int | None = None
    page: int | None = None
    document_id: str | None = None
    filename: str | None = None
    section: str | None = None
    location: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    format: str | None = None


class ToolTrace(BaseModel):
    """Execution trace entry for a single tool invocation."""

    name: str
    input: dict[str, Any] = Field(default_factory=dict)
    status: ToolStatus = "ok"
    summary: str
    duration_ms: float = Field(default=0.0, ge=0.0)


class StatusEvent(BaseModel):
    """SSE status event payload."""

    message: str


class ProviderStatusEvent(StatusEvent):
    """Safe progress metadata for a request-local provider attempt."""

    kind: Literal["provider"] = "provider"
    phase: Literal["trying", "failed", "responded", "fallback"]
    provider: str
    model: str
    slot: int | None = None


class RetrievedSource(BaseModel):
    """Location of a ranked passage delivered to the answer stage."""

    document_id: str
    filename: str
    page: int | None = None
    section: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    retrieval_method: str | None = None
    semantic_score: float | None = None
    embedding_model: str | None = None


class AnswerEvent(BaseModel):
    """SSE answer event payload."""

    answer: str
    answer_mode: Literal["llm", "extractive"] | None = None
    abstained: bool | None = None
    retrieval_mode: str | None = None
    conversation_id: str | None = None
    answer_provider: str | None = Field(
        default=None, description="Provider that produced the answer."
    )
    answer_model: str | None = Field(
        default=None, description="Model used to draft or select the returned answer."
    )
    citations: list[Citation] = Field(default_factory=list)
    tools: list[ToolTrace] = Field(default_factory=list)
    retrieved_sources: list[RetrievedSource] | None = None


class ErrorEvent(BaseModel):
    """SSE error event payload."""

    message: str


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok"] = "ok"
    retrieval_mode: Literal["demo", "dense", "hybrid"]
    orchestrator: Literal["plain", "langgraph"]
    provider: str


class FinancialRow(BaseModel):
    """Single annual financial record from Postgres or demo CSV fixture."""

    company: str
    year: int
    revenue: Decimal
    operating_profit: Decimal
    currency: str
    unit: str
    source_url: str | None = "/demo/financials.csv"
    source_page: int | None = Field(default=None, ge=1)


class OperatingMarginResult(BaseModel):
    """Decimal operating margin computed for a single company and year."""

    company: str
    year: int
    revenue: Decimal
    operating_profit: Decimal
    currency: str
    unit: str
    operating_margin_ratio: Decimal
    operating_margin_pct: Decimal


class OperatingMarginYoYResult(BaseModel):
    """Decimal year-over-year operating margin comparison."""

    company: str
    prior_year: int
    current_year: int
    prior: OperatingMarginResult
    current: OperatingMarginResult
    margin_change_pct_points: Decimal
    margin_change_bps: Decimal
    revenue_change_abs: Decimal
    revenue_change_pct: Decimal | None
    operating_profit_change_abs: Decimal
    operating_profit_change_pct: Decimal | None


class EvidenceItem(BaseModel):
    """Grounding source record against which exact quotes are validated."""

    id: str
    kind: CitationKind
    title: str
    text: str
    url: str | None = None
    company: str | None = None
    year: int | None = None
    page: int | None = None
    document_id: str | None = None
    filename: str | None = None
    section: str | None = None
    location: str | None = None
    row_start: int | None = None
    row_end: int | None = None
    format: str | None = None


class QuotedClaim(BaseModel):
    """Proposed citation claiming an exact quote from an evidence item."""

    model_config = ConfigDict(extra="ignore")

    evidence_id: str = Field(..., min_length=1)
    quote: str = Field(..., min_length=1)


class DraftAnswer(BaseModel):
    """Structured answer draft returned by an LLM or deterministic synthesizer."""

    model_config = ConfigDict(extra="ignore")

    answer: str = ""
    citations: list[QuotedClaim] = Field(default_factory=list)
    abstained: bool = False
    missing_years: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _ensure_answer_text(self) -> DraftAnswer:
        if not self.answer.strip():
            if self.abstained:
                self.answer = "I could not find supporting evidence to answer this question."
            else:
                raise ValueError("answer must be non-empty when abstained is false")
        return self


class PlannerDecision(BaseModel):
    """Single bounded step chosen by the planner."""

    model_config = ConfigDict(extra="ignore")

    action: PlannerAction
    query: str | None = Field(default=None, max_length=1000)
    company: str | None = Field(default=None, max_length=200)
    years: list[int] = Field(default_factory=list, max_length=6)
    limit: int = Field(default=5, ge=1, le=20)
    reason: str = ""
