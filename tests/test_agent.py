"""Tests for agentic_rag.agent planner, abstention, and quote validation."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.agent import (
    FinancialAgent,
    extract_years,
    validate_and_build_citations,
)
from agentic_rag.config import Settings
from agentic_rag.finance import CsvFinancialRepository
from agentic_rag.models import ChatRequest, EvidenceItem, QuotedClaim
from agentic_rag.providers import UnverifiedAnswerError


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


def test_agent_rejects_unverified_citations(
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
    with pytest.raises(UnverifiedAnswerError):
        asyncio.run(
            agent.run(
                ChatRequest(
                    question="What drove performance in FY25?",
                    company="Northstar Components",
                    year=2025,
                )
            )
        )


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


def test_agent_propagates_provider_errors(tmp_path: Path) -> None:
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
    with pytest.raises(ProviderResponseError):
        asyncio.run(
            agent.run(
                ChatRequest(
                    question="What was Northstar's YoY operating margin change from FY24 to FY25?",
                    company="Northstar Components",
                )
            )
        )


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


def test_agent_preserves_validated_draft_answer_with_computed_math_and_multi_facts(
    tmp_path: Path,
) -> None:
    csv_path = _make_demo_csv(tmp_path)
    hits = [
        FakeHit(
            company="Microsoft Corporation",
            year=2025,
            page=52,
            title="Microsoft FY25 Form 10-K | Cash flow statement",
            text=(
                "Microsoft reported $136,162 million in net operating cash flow "
                "and $64,551 million in cash additions to property and equipment for FY25."
            ),
            url="https://example.com/fy25.pdf#page=52",
            score=14.0,
        )
    ]
    provider = FakeProvider(
        [
            {"action": "search_documents", "query": "cash flow", "years": [2025]},
            {"action": "answer"},
            {
                "answer": (
                    "Net operating cash flow minus property and equipment additions was "
                    "$71,611 million ($136,162 million minus $64,551 million)."
                ),
                "citations": [
                    {
                        "evidence_id": "doc-1",
                        "quote": (
                            "Microsoft reported $136,162 million in net operating cash flow "
                            "and $64,551 million in cash additions to property and equipment "
                            "for FY25."
                        ),
                    }
                ],
                "abstained": False,
            },
        ]
    )
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=4)
    agent = FinancialAgent(
        settings=settings,
        searcher=FakeSearcher(hits),
        finance_repo=CsvFinancialRepository(csv_path),
        provider=provider,
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question=(
                    "Using Microsoft's FY25 cash flow statement, calculate net operating cash "
                    "flow minus cash additions to property and equipment."
                ),
                company="Microsoft Corporation",
                year=2025,
            )
        )
    )
    assert "$71,611 million" in result.answer
    assert "[1]" in result.answer
    assert result.answer_model == "fake-1"
    assert len(result.citations) == 1
    assert result.citations[0].page == 52


def test_agent_forces_search_documents_when_planner_only_queries_financials(
    tmp_path: Path,
) -> None:
    csv_path = tmp_path / "financials.csv"
    csv_path.write_text(
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            "Microsoft Corporation,2025,281724,128528,USD,million,https://example.com/fy25.pdf#page=49,49\n"
        ),
        encoding="utf-8",
    )
    hits = [
        FakeHit(
            company="Microsoft Corporation",
            year=2025,
            page=49,
            title="Microsoft FY25 Form 10-K | Consolidated income statement",
            text=(
                "Microsoft reported FY25 revenue of $281,724 million and operating income of "
                "$128,528 million. FY25 net income was $101,832 million and diluted earnings "
                "per share were $13.64."
            ),
            url="https://example.com/fy25.pdf#page=49",
            score=12.0,
        )
    ]
    provider = FakeProvider(
        [
            {"action": "query_financials", "company": "Microsoft Corporation", "years": [2025]},
            {"action": "answer"},
            {"action": "answer"},
            {
                "answer": "Microsoft's FY25 diluted EPS was $13.64 [doc-1].",
                "citations": [
                    {
                        "evidence_id": "doc-1",
                        "quote": "diluted earnings per share were $13.64.",
                    }
                ],
                "abstained": False,
            },
        ]
    )
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=4)
    agent = FinancialAgent(
        settings=settings,
        searcher=FakeSearcher(hits),
        finance_repo=CsvFinancialRepository(csv_path),
        provider=provider,
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question="What was Microsoft's consolidated diluted earnings per share in FY25?",
                company="Microsoft Corporation",
                year=2025,
            )
        )
    )
    assert any(t.name == "search_documents" for t in result.tools)
    assert "$13.64" in result.answer
    assert len(result.citations) == 1
    assert result.citations[0].page == 49


def test_agent_gross_margin_does_not_substitute_operating_margin(tmp_path: Path) -> None:
    csv_path = tmp_path / "financials.csv"
    csv_path.write_text(
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            "Microsoft Corporation,2025,281724,128528,USD,million,https://example.com/fy25.pdf#page=49,49\n"
        ),
        encoding="utf-8",
    )
    hits = [
        FakeHit(
            company="Microsoft Corporation",
            year=2025,
            page=37,
            title="Microsoft FY25 Form 10-K | Management discussion",
            text=(
                "Microsoft Cloud gross margin was 69%. Expanding AI infrastructure put downward "
                "pressure on that margin, and efficiencies in Azure partially offset the impact."
            ),
            url="https://example.com/fy25.pdf#page=37",
            score=11.9,
        )
    ]
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    agent = FinancialAgent(
        settings=settings,
        searcher=FakeSearcher(hits),
        finance_repo=CsvFinancialRepository(csv_path),
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question=(
                    "What was Microsoft Cloud gross margin in FY25, and what put downward "
                    "pressure on it?"
                ),
                company="Microsoft Corporation",
                year=2025,
            )
        )
    )
    assert "69%" in result.answer
    assert "AI infrastructure" in result.answer
    assert "45.62%" not in result.answer
    assert all(t.name != "compute_margin" for t in result.tools)
    assert [c.page for c in result.citations] == [37]


def test_agent_requires_document_evidence_for_explicit_financial_scope(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    repo = CsvFinancialRepository(_make_demo_csv(tmp_path))
    searcher = FakeSearcher(
        [
            FakeHit(
                company="Northstar Components",
                year=2025,
                page=12,
                title="FY25 operations",
                text=(
                    "Company-wide capital expenditures were $20 million. "
                    "Consolidated gross margin was 35%. Product Atlas shipped in October."
                ),
                url="/demo/northstar-fy25.md",
                score=1.0,
            )
        ]
    )
    agent = FinancialAgent(settings=settings, searcher=searcher, finance_repo=repo)
    for question in (
        "What were capital expenditures specifically in Lake County in FY25?",
        "What was the FY25 gross margin of Product Atlas as a standalone product?",
    ):
        answer = asyncio.run(agent.run(ChatRequest(question=question, year=2025)))
        assert "specific scope requested" in answer.answer
        assert not answer.citations

    searcher.hits.append(
        FakeHit(
            company="Northstar Components",
            year=2025,
            page=13,
            title="FY25 product results",
            text="Product Atlas gross margin was 28%.",
            url="/demo/northstar-fy25.md",
            score=2.0,
        )
    )
    supported = asyncio.run(
        agent.run(
            ChatRequest(
                question="What was the FY25 gross margin of Product Atlas as a standalone product?",
                year=2025,
            )
        )
    )
    assert "28%" in supported.answer
    assert any(citation.page == 13 for citation in supported.citations)


def test_agent_fails_closed_after_schema_error_then_provider_error(tmp_path: Path) -> None:
    from agentic_rag.providers import ProviderResponseError

    csv_path = _make_demo_csv(tmp_path)
    searcher = FakeSearcher(_sample_hits())
    repo = CsvFinancialRepository(csv_path)

    class SchemaThenFailProvider:
        name = "flaky"
        model = "flaky-1"

        def __init__(self) -> None:
            self.calls = 0

        async def generate_text(self, **kwargs: Any) -> str:
            raise ProviderResponseError("HTTP 503")

        async def generate_json(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            if self.calls == 1:
                return {"action": "search_documents", "query": "throughput", "years": [2024]}
            if self.calls == 2:
                return {"action": "answer"}
            if self.calls == 3:
                return {"answer": "", "citations": [], "abstained": False}
            raise ProviderResponseError("All LLM providers failed: HTTP 503")

        async def aclose(self) -> None:
            return None

    settings = Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=4)
    agent = FinancialAgent(
        settings=settings,
        searcher=searcher,
        finance_repo=repo,
        provider=SchemaThenFailProvider(),
    )
    with pytest.raises(ProviderResponseError):
        asyncio.run(
            agent.run(
                ChatRequest(
                    question="How did automation affect factory throughput in FY24?",
                    company="Northstar Components",
                    year=2024,
                )
            )
        )


def test_deterministic_fallback_computes_cash_flow_diff_and_multi_sentence_excerpts(
    tmp_path: Path,
) -> None:
    import json

    from agentic_rag.retrieval import DemoSearcher

    csv_path = _make_demo_csv(tmp_path)
    chunks = [
        {
            "company": "Microsoft Corporation",
            "year": 2025,
            "page": 52,
            "title": "FY25 Cash Flow",
            "text": (
                "Microsoft reported $136,162 million in net operating cash flow and "
                "$64,551 million in cash additions to property and equipment for FY25."
            ),
            "url": "https://example.com/fy25.pdf#page=52",
        },
        {
            "company": "Microsoft Corporation",
            "year": 2025,
            "page": 49,
            "title": "FY25 Income",
            "text": "Microsoft reported FY25 revenue of $281,724 million.",
            "url": "https://example.com/fy25.pdf#page=49",
        },
        {
            "company": "Microsoft Corporation",
            "year": 2024,
            "page": 76,
            "title": "FY24 Business combinations",
            "text": (
                "Microsoft completed its Activision Blizzard acquisition on October 13, 2023. "
                "The preliminary purchase price allocation disclosed total consideration of "
                "$75,408 million and $50,969 million of goodwill."
            ),
            "url": "https://example.com/fy24.pdf#page=76",
        },
        {
            "company": "Microsoft Corporation",
            "year": 2025,
            "page": 77,
            "title": "FY25 Leases",
            "text": (
                "At the end of FY25, Microsoft reported $46,172 million of total finance lease "
                "liabilities and $22,861 million of total operating lease liabilities."
            ),
            "url": "https://example.com/fy25.pdf#page=77",
        },
    ]
    (tmp_path / "chunks.jsonl").write_text(
        "\n".join(json.dumps(item) for item in chunks) + "\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    agent = FinancialAgent(
        settings=settings,
        searcher=DemoSearcher(tmp_path),
        finance_repo=CsvFinancialRepository(csv_path),
    )

    cf_res = asyncio.run(
        agent.run(
            ChatRequest(
                question=(
                    "Using Microsoft's FY25 cash flow statement, calculate net operating cash "
                    "flow minus cash additions to property and equipment."
                ),
                company="Microsoft Corporation",
                year=2025,
            )
        )
    )
    assert "71,611" in cf_res.answer
    assert [c.page for c in cf_res.citations] == [52]

    act_res = asyncio.run(
        agent.run(
            ChatRequest(
                question=(
                    "When did Microsoft complete the Activision Blizzard acquisition, and what "
                    "was the total consideration in the FY24 preliminary allocation?"
                ),
                company="Microsoft Corporation",
                year=2024,
            )
        )
    )
    assert "October 13, 2023" in act_res.answer
    assert "$75,408 million" in act_res.answer
    assert [c.page for c in act_res.citations] == [76]

    lease_res = asyncio.run(
        agent.run(
            ChatRequest(
                question=(
                    "What was the combined total of Microsoft's finance and operating lease "
                    "liabilities at the end of FY25?"
                ),
                company="Microsoft Corporation",
                year=2025,
            )
        )
    )
    assert "69,033" in lease_res.answer
    assert [c.page for c in lease_res.citations] == [77]


def test_deterministic_fallback_computes_service_revenue_share_with_three_amounts(
    tmp_path: Path,
) -> None:
    import json

    from agentic_rag.retrieval import DemoSearcher

    csv_path = tmp_path / "financials.csv"
    csv_path.write_text(
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            "Microsoft Corporation,2025,281724,128528,USD,million,https://example.com/fy25.pdf#page=49,49\n"
        ),
        encoding="utf-8",
    )
    chunks = [
        {
            "company": "Microsoft Corporation",
            "year": 2025,
            "page": 49,
            "title": "Microsoft FY25 Form 10-K | Consolidated income statement",
            "text": (
                "Microsoft reported FY25 revenue of $281,724 million and operating income of "
                "$128,528 million. Service and other revenue accounted for $217,778 million."
            ),
            "url": "https://example.com/fy25.pdf#page=49",
        },
        {
            "company": "Microsoft Corporation",
            "year": 2025,
            "page": 84,
            "title": "Microsoft FY25 Form 10-K | Geographic revenue",
            "text": (
                "In FY25 Microsoft attributed $144,546 million in revenue to the United States "
                "and $137,178 million to other countries."
            ),
            "url": "https://example.com/fy25.pdf#page=84",
        },
    ]
    (tmp_path / "chunks.jsonl").write_text(
        "\n".join(json.dumps(item) for item in chunks) + "\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=None, demo_data_dir=tmp_path, llm_provider="none")
    agent = FinancialAgent(
        settings=settings,
        searcher=DemoSearcher(tmp_path),
        finance_repo=CsvFinancialRepository(csv_path),
    )
    res = asyncio.run(
        agent.run(
            ChatRequest(
                question=(
                    "What percentage of Microsoft's consolidated FY25 revenue came from service "
                    "and other revenue? Round to one decimal place."
                ),
                company="Microsoft Corporation",
                year=2025,
            )
        )
    )
    assert "77.3%" in res.answer
    assert [c.page for c in res.citations] == [49]


def test_legacy_unverified_draft_advances_to_next_live_profile(tmp_path, caplog):
    from agentic_rag.providers import FallbackProvider

    primary = FakeProvider(
        [
            {"action": "search_documents", "query": "operating margin", "years": [2025]},
            {"action": "answer"},
            {
                "answer": "unsupported [doc-99]",
                "citations": [{"evidence_id": "private-fixture-generated-id", "quote": "fake"}],
                "abstained": False,
            },
        ]
    )
    secondary = FakeProvider(
        [
            {
                "answer": "Higher wafer utilization and disciplined SG&A expanded operating margin [doc-1].",
                "citations": [
                    {
                        "evidence_id": "doc-1",
                        "quote": "Higher wafer utilization and disciplined SG&A expanded operating margin in FY25.",
                    }
                ],
                "abstained": False,
            },
        ]
    )
    primary.name, primary.model = "gemini", "primary-fixture"
    secondary.name, secondary.model = "groq", "backup-fixture"
    settings = Settings(
        _env_file=None, demo_data_dir=tmp_path, max_steps=3, allow_extractive_fallback=False
    )
    chain = FallbackProvider([primary, secondary])
    create_csv = _make_demo_csv(tmp_path)
    agent = FinancialAgent(
        settings=settings,
        searcher=FakeSearcher(_sample_hits()),
        finance_repo=CsvFinancialRepository(create_csv),
        provider=chain,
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
    assert result.answer_provider == "groq" and result.answer_model == "backup-fixture"
    assert result.citations and "wafer" in result.answer
    assert primary.calls == 4 and secondary.calls == 1
    assert "private-fixture-generated-id" not in caplog.text


def test_legacy_invalid_abstention_advances_to_other_live_account(tmp_path):
    from agentic_rag.providers import FallbackProvider

    primary = FakeProvider(
        [
            {"action": "answer"},
            {"answer": "", "citations": [], "abstained": True},
        ]
    )
    secondary = FakeProvider(
        [
            {
                "answer": "The source documents do not contain FY27 results.",
                "citations": [],
                "abstained": True,
            }
        ]
    )
    primary.name, primary.model = "gemini", "primary-fixture"
    secondary.name, secondary.model = "groq", "backup-fixture"
    agent = FinancialAgent(
        settings=Settings(_env_file=None, demo_data_dir=tmp_path),
        searcher=FakeSearcher(_sample_hits()),
        finance_repo=CsvFinancialRepository(_make_demo_csv(tmp_path)),
        provider=FallbackProvider([primary, secondary]),
    )
    result = asyncio.run(
        agent.run(
            ChatRequest(
                question="What were FY27 results for Northstar Components?",
                company="Northstar Components",
                year=2027,
            )
        )
    )
    assert result.answer_provider == "groq" and result.answer_model == "backup-fixture"
    assert result.abstained is True and not result.citations
    assert secondary.calls == 1


def test_legacy_bare_unknown_marker_is_not_accepted():
    from agentic_rag.financial_evidence import _find_invalid_inline_ids

    assert _find_invalid_inline_ids("Unsupported source doc-99.", {"doc-1"}, {"doc-1"})


def test_legacy_numeric_markers_are_not_duplicated(tmp_path):
    provider = FakeProvider(
        [
            {"action": "search_documents", "query": "operating margin", "years": [2025]},
            {"action": "answer"},
            {
                "answer": "Higher wafer utilization and disciplined SG&A expanded operating margin [1].",
                "citations": [
                    {
                        "evidence_id": "doc-1",
                        "quote": "Higher wafer utilization and disciplined SG&A expanded operating margin in FY25.",
                    }
                ],
                "abstained": False,
            },
        ]
    )
    agent = FinancialAgent(
        settings=Settings(_env_file=None, demo_data_dir=tmp_path, max_steps=3),
        searcher=FakeSearcher(_sample_hits()),
        finance_repo=CsvFinancialRepository(_make_demo_csv(tmp_path)),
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
    assert result.answer.count("[1]") == 1 and "doc-1" not in result.answer
