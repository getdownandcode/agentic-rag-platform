"""Tests for agentic_rag.agent planner, abstention, and quote validation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentic_rag.agent import (
    FinancialAgent,
    extract_years,
    validate_and_build_citations,
)
from agentic_rag.config import Settings
from agentic_rag.finance import CsvFinancialRepository
from agentic_rag.models import ChatRequest, EvidenceItem, QuotedClaim


@dataclass(frozen=True)
class FakeHit:
    company: str
    year: int | None
    page: int | None
    title: str
    text: str
    url: str | None
    score: float


class FakeSearcher:
    def __init__(self, hits: list[FakeHit]) -> None:
        self.hits = hits
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        *,
        company: str | None = None,
        year: int | None = None,
        limit: int = 5,
    ) -> list[FakeHit]:
        self.calls.append({"query": query, "company": company, "year": year, "limit": limit})
        results: list[FakeHit] = []
        for hit in self.hits:
            if company and hit.company.lower() != company.lower():
                continue
            if year is not None and hit.year != year:
                continue
            results.append(hit)
        return results[:limit]


class FakeProvider:
    name = "fake"
    model = "fake-1"

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        raise NotImplementedError

    async def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> dict[str, Any]:
        index = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[index]

    async def aclose(self) -> None:
        return None


def _make_demo_csv(tmp_path: Path) -> Path:
    path = tmp_path / "financials.csv"
    path.write_text(
        (
            "company,year,revenue,operating_profit,currency,unit\n"
            "Northstar Components,2024,400.00,60.00,USD,millions\n"
            "Northstar Components,2025,500.00,90.00,USD,millions\n"
        ),
        encoding="utf-8",
    )
    return path


def _sample_hits() -> list[FakeHit]:
    return [
        FakeHit(
            company="Northstar Components",
            year=2024,
            page=2,
            title="Northstar Components FY24 Annual Report",
            text="In FY24, automation investments improved factory throughput by 12%.",
            url="/demo/northstar-fy24.md",
            score=0.92,
        ),
        FakeHit(
            company="Northstar Components",
            year=2025,
            page=3,
            title="Northstar Components FY25 Annual Report",
            text="Higher wafer utilization and disciplined SG&A expanded operating margin in FY25.",
            url="/demo/northstar-fy25.md",
            score=0.96,
        ),
    ]


def test_extract_years_handles_fy_shorthand_and_ignores_currency() -> None:
    assert extract_years("Compare FY24 vs FY25 operating margin.") == [2024, 2025]
    assert extract_years("What changed between 2023 and FY'24?") == [2023, 2024]
    assert extract_years("Sales reached $2024 million in total.") == []


def test_validate_and_build_citations_enforces_ids_and_exact_quotes() -> None:
    evidence = {
        "doc-1": EvidenceItem(
            id="doc-1",
            kind="document",
            title="FY25 Report",
            text="Higher wafer utilization expanded operating margin in FY25.",
            url="/demo/fy25.md",
            company="Northstar Components",
            year=2025,
            page=3,
        )
    }
    citations, errors = validate_and_build_citations(
        [
            QuotedClaim(
                evidence_id="doc-1",
                quote="Higher wafer utilization expanded operating margin",
            ),
            QuotedClaim(evidence_id="doc-99", quote="Higher wafer utilization"),
            QuotedClaim(
                evidence_id="doc-1",
                quote="higher wafer utilization expanded operating margin",
            ),
        ],
        evidence,
    )
    assert len(citations) == 1
    assert citations[0].id == "doc-1"
    assert citations[0].excerpt == "Higher wafer utilization expanded operating margin"
    assert len(errors) == 2


def test_agent_plain_planner_computes_northstar_yoy_margin(tmp_path: Path) -> None:
    csv_path = _make_demo_csv(tmp_path)
    searcher = FakeSearcher(_sample_hits())
    repo = CsvFinancialRepository(csv_path)
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    statuses: list[str] = []

    async def on_status(message: str) -> None:
        statuses.append(message)

    agent = FinancialAgent(settings=settings, searcher=searcher, finance_repo=repo)
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question="What was Northstar's YoY operating margin change from FY24 to FY25?",
            ),
            on_status=on_status,
        )
    )

    assert "15.00%" in result.answer
    assert "18.00%" in result.answer
    assert "+3.00 percentage points (+300 bps)" in result.answer
    assert statuses
    citation_ids = {c.id for c in result.citations}
    assert citation_ids == {"1", "2", "3"}
    assert {c.kind for c in result.citations} == {"calculation", "financial"}
    assert any(c.url == "/demo/financials.csv" for c in result.citations)
    assert [t.name for t in result.tools] == [
        "search_documents",
        "search_documents",
        "query_financials",
        "compute_margin",
    ]
    assert all(call["company"] == "Northstar Components" for call in searcher.calls)


def test_agent_abstains_on_missing_year_without_hallucinating(tmp_path: Path) -> None:
    csv_path = _make_demo_csv(tmp_path)
    searcher = FakeSearcher(_sample_hits())
    repo = CsvFinancialRepository(csv_path)
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    agent = FinancialAgent(settings=settings, searcher=searcher, finance_repo=repo)

    result = asyncio.run(
        agent.run(
            ChatRequest(
                question="Compare Northstar Components FY23 vs FY24 operating margin.",
                company="Northstar Components",
            )
        )
    )
    assert "FY2023" in result.answer
    assert "FY2024, FY2025" in result.answer
    assert result.citations == []
    assert all(t.name != "compute_margin" for t in result.tools)


def test_agent_abstains_when_provider_fails_exact_quote_validation(
    tmp_path: Path,
) -> None:
    csv_path = _make_demo_csv(tmp_path)
    searcher = FakeSearcher(_sample_hits())
    repo = CsvFinancialRepository(csv_path)
    provider = FakeProvider(
        [
            {"action": "search_documents", "query": "margin", "years": [2025]},
            {"action": "answer"},
            {
                "answer": "Margin doubled [doc-99].",
                "citations": [{"evidence_id": "doc-99", "quote": "fabricated"}],
                "abstained": False,
            },
            {
                "answer": "Margin tripled [doc-1].",
                "citations": [{"evidence_id": "doc-1", "quote": "not in source"}],
                "abstained": False,
            },
        ]
    )
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=3)
    agent = FinancialAgent(
        settings=settings,
        searcher=searcher,
        finance_repo=repo,
        provider=provider,
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question="What drove performance in FY25?",
                company="Northstar Components",
                year=2025,
            )
        )
    )
    assert result.citations == []
    assert "abstaining" in result.answer.lower()


def test_agent_provider_calc_answer_includes_supporting_financial_citations(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "financials.csv"
    csv_path.write_text(
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            "Northstar Components,2024,400.00,60.00,USD,millions,/demo/fy24.pdf,56\n"
            "Northstar Components,2025,500.00,90.00,USD,millions,/demo/fy25.pdf,49\n"
        ),
        encoding="utf-8",
    )
    searcher = FakeSearcher(_sample_hits())
    repo = CsvFinancialRepository(csv_path)
    calc_excerpt = (
        "Northstar Components operating margin increased from 15.00% (FY2024) "
        "to 18.00% (FY2025), a change of +3.00 percentage points (+300 bps)."
    )
    provider = FakeProvider(
        [
            {
                "action": "query_financials",
                "company": "Northstar Components",
                "years": [2024, 2025],
            },
            {
                "action": "compute_margin",
                "company": "Northstar Components",
                "years": [2024, 2025],
            },
            {"action": "answer"},
            {
                "answer": f"{calc_excerpt} [calc-1]",
                "citations": [
                    {
                        "evidence_id": "calc-1",
                        "quote": "+3.00 percentage points (+300 bps)",
                    }
                ],
                "abstained": False,
            },
        ]
    )
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=4)
    agent = FinancialAgent(
        settings=settings,
        searcher=searcher,
        finance_repo=repo,
        provider=provider,
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question="What was Northstar's YoY operating margin change from FY24 to FY25?",
                company="Northstar Components",
            )
        )
    )

    assert len(result.citations) == 3
    assert result.answer_model == "fake-1"
    assert [c.id for c in result.citations] == ["1", "2", "3"]
    assert result.citations[0].kind == "calculation"
    assert result.citations[1].kind == "financial"
    assert result.citations[1].year == 2024
    assert result.citations[1].page == 56
    assert result.citations[2].kind == "financial"
    assert result.citations[2].year == 2025
    assert result.citations[2].page == 49
    assert "[1] [2] [3]" in result.answer
    assert "calc-1" not in result.answer
    assert "fin-" not in result.answer


def test_agent_falls_back_to_deterministic_on_provider_error(tmp_path: Path) -> None:
    from agentic_rag.providers import ProviderResponseError

    csv_path = _make_demo_csv(tmp_path)
    searcher = FakeSearcher(_sample_hits())
    repo = CsvFinancialRepository(csv_path)

    class FailingProvider:
        name = "failing"
        model = "failing-1"

        async def generate_text(self, **kwargs: Any) -> str:
            raise ProviderResponseError("HTTP 429")

        async def generate_json(self, **kwargs: Any) -> dict[str, Any]:
            raise ProviderResponseError("HTTP 429")

        async def aclose(self) -> None:
            return None

    settings = Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=4)
    agent = FinancialAgent(
        settings=settings,
        searcher=searcher,
        finance_repo=repo,
        provider=FailingProvider(),
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question="What was Northstar's YoY operating margin change from FY24 to FY25?",
                company="Northstar Components",
            )
        )
    )
    assert "15.00%" in result.answer
    assert "18.00%" in result.answer
    assert result.answer_model is None
    assert len(result.citations) == 3
    assert "abstaining" not in result.answer.lower()


def test_agent_runs_search_fallback_and_preserves_computed_draft_answer(tmp_path: Path) -> None:
    csv_path = _make_demo_csv(tmp_path)
    cash_hit = FakeHit(
        company="Northstar Components",
        year=2025,
        page=52,
        title="Northstar FY25 Cash Flow",
        text=(
            "Northstar reported $136,162 million in net operating cash flow and "
            "$64,551 million in cash additions to property and equipment for FY25."
        ),
        url="/demo/fy25.pdf#page=52",
        score=0.95,
    )
    searcher = FakeSearcher([cash_hit])
    repo = CsvFinancialRepository(csv_path)
    provider = FakeProvider(
        [
            # Planner mistakenly skips search_documents and only calls query_financials
            {
                "action": "query_financials",
                "company": "Northstar Components",
                "years": [2025],
            },
            {"action": "answer"},
            {
                "answer": (
                    "Net operating cash flow minus property additions was "
                    "$71,611 million ($136,162 - $64,551) [doc-1]."
                ),
                "citations": [
                    {
                        "evidence_id": "doc-1",
                        "quote": (
                            "Northstar reported $136,162 million in net operating cash flow and "
                            "$64,551 million in cash additions to property and equipment for FY25."
                        ),
                    }
                ],
                "abstained": False,
            },
        ]
    )
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=4, max_tool_calls=6)
    agent = FinancialAgent(
        settings=settings,
        searcher=searcher,
        finance_repo=repo,
        provider=provider,
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question=(
                    "Using FY25 cash flow, calculate net operating cash flow minus "
                    "cash additions to property and equipment."
                ),
                company="Northstar Components",
                year=2025,
            )
        )
    )
    assert any(t.name == "search_documents" for t in result.tools)
    assert "$71,611 million" in result.answer
    assert "[1]" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].page == 52
