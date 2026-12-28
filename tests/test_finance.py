"""Tests for agentic_rag.finance repositories and Decimal calculators."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from agentic_rag.config import Settings
from agentic_rag.finance import (
    CsvFinancialRepository,
    PostgresFinancialRepository,
    build_financial_repository,
    calculate_operating_margin,
    calculate_operating_margin_yoy,
    format_financial_row,
    format_yoy_summary,
)
from agentic_rag.models import FinancialRow


def _write_csv(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_csv_repository_reads_northstar_fixture_and_filters(tmp_path: Path) -> None:
    csv_file = _write_csv(
        tmp_path / "financials.csv",
        (
            "company,year,revenue,operating_profit,currency,unit\n"
            "Northstar Components,2024,400.00,60.00,USD,millions\n"
            "Northstar Components,2025,500.00,90.00,USD,millions\n"
        ),
    )
    repo = CsvFinancialRepository(csv_file)
    assert repo.list_companies() == ["Northstar Components"]

    all_rows = repo.get_financials(company="northstar components")
    assert len(all_rows) == 2
    assert all_rows[0].source_url == "/demo/financials.csv"
    assert all_rows[0].revenue == Decimal("400.00")
    assert all_rows[1].operating_profit == Decimal("90.00")

    fy25 = repo.get_financials(company="Northstar Components", years=[2025])
    assert [r.year for r in fy25] == [2025]

    fy23 = repo.get_financials(company="Northstar Components", years=[2023])
    assert fy23 == []


def test_csv_repository_rejects_missing_columns(tmp_path: Path) -> None:
    csv_file = _write_csv(
        tmp_path / "financials.csv",
        "company,year,revenue\nNorthstar Components,2024,400\n",
    )
    repo = CsvFinancialRepository(csv_file)
    with pytest.raises(ValueError, match="missing required columns"):
        repo.get_financials()


def test_postgres_repository_uses_parameterized_queries() -> None:
    executed: list[tuple[str, tuple[Any, ...]]] = []
    closed = {"value": False}

    class FakeCursor:
        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
            executed.append((sql, params))

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [
                (
                    "Northstar Components",
                    2024,
                    Decimal("400.00"),
                    Decimal("60.00"),
                    "USD",
                    "millions",
                )
            ]

    class FakeConnection:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def close(self) -> None:
            closed["value"] = True

    repo = PostgresFinancialRepository(
        "postgresql://user:secret@localhost:5432/rag",
        table_name="public.financials",
        connect=FakeConnection,
    )
    rows = repo.get_financials(
        company="Northstar' OR '1'='1",
        years=[2024, 2025],
    )
    assert closed["value"] is True
    assert len(rows) == 1
    assert rows[0].source_url is None
    assert rows[0].source_page is None

    sql, params = executed[0]
    assert 'FROM "public"."financials"' in sql
    assert "to_jsonb(financials_row)->>'source_url'" in sql
    assert "to_jsonb(financials_row)->>'source_page'" in sql
    assert "LOWER(company) = LOWER(%s)" in sql
    assert "year = ANY(%s)" in sql
    assert "OR '1'='1" not in sql
    assert params == ("Northstar' OR '1'='1", [2024, 2025])


def test_postgres_repository_reads_optional_source_metadata_and_never_exposes_dsn() -> None:
    fy24_url = "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2024.pdf#page=56"
    fy25_url = "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49"
    dsn = "postgresql://user:super-secret@localhost:5432/rag"

    class FakeCursor:
        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, _sql: str, _params: tuple[Any, ...] = ()) -> None:
            return None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [
                (
                    "Microsoft",
                    2025,
                    Decimal("281724"),
                    Decimal("128528"),
                    "USD",
                    "millions",
                    fy25_url,
                    "49",
                ),
                (
                    "Microsoft",
                    2024,
                    Decimal("245122"),
                    Decimal("109433"),
                    "USD",
                    "millions",
                    fy24_url,
                    56,
                ),
            ]

    class FakeConnection:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def close(self) -> None:
            return None

    repo = PostgresFinancialRepository(dsn, connect=FakeConnection)
    assert "super-secret" not in repr(repo)
    rows = repo.get_financials(company="Microsoft", years=[2024, 2025])
    assert [(r.year, r.revenue, r.operating_profit, r.source_url, r.source_page) for r in rows] == [
        (2025, Decimal("281724"), Decimal("128528"), fy25_url, 49),
        (2024, Decimal("245122"), Decimal("109433"), fy24_url, 56),
    ]
    assert all("super-secret" not in (r.source_url or "") for r in rows)


def test_postgres_repository_rejects_unexpected_column_count() -> None:
    class FakeCursor:
        def __enter__(self) -> FakeCursor:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def execute(self, _sql: str, _params: tuple[Any, ...] = ()) -> None:
            return None

        def fetchall(self) -> list[tuple[Any, ...]]:
            return [
                ("Microsoft", 2025, Decimal("281724"), Decimal("128528"), "USD", "millions", None)
            ]

    class FakeConnection:
        def cursor(self) -> FakeCursor:
            return FakeCursor()

        def close(self) -> None:
            return None

    repo = PostgresFinancialRepository(
        "postgresql://user:secret@localhost/rag", connect=FakeConnection
    )
    with pytest.raises(ValueError, match="Expected 6 or 8 columns"):
        repo.get_financials()


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://example.com/report.pdf",
        "https://user:pass@example.com/report.pdf",
        "//evil.example/report.pdf",
        "/demo/../private.pdf",
        "demo/financials.csv",
        "postgresql://user:secret@localhost:5432/rag",
    ],
)
def test_source_url_validation_reuses_ingest_validator_and_blocks_unsafe_values(
    tmp_path: Path,
    bad_url: str,
) -> None:
    csv_file = _write_csv(
        tmp_path / "financials.csv",
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            f"Microsoft,2025,281724,128528,USD,millions,{bad_url},49\n"
        ),
    )
    repo = CsvFinancialRepository(csv_file)
    with pytest.raises(ValueError) as exc_info:
        repo.get_financials()
    assert "secret" not in str(exc_info.value)


def test_csv_repository_accepts_https_and_root_relative_source_metadata(tmp_path: Path) -> None:
    https_url = "https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf#page=49"
    csv_file = _write_csv(
        tmp_path / "financials.csv",
        (
            "company,year,revenue,operating_profit,currency,unit,source_url,source_page\n"
            "Microsoft,2024,245122,109433,USD,millions,/demo/msft-2024.pdf#page=56,56\n"
            f"Microsoft,2025,281724,128528,USD,millions,{https_url},49\n"
        ),
    )
    repo = CsvFinancialRepository(csv_file)
    rows = repo.get_financials(company="Microsoft")
    assert rows[0].source_url == "/demo/msft-2024.pdf#page=56"
    assert rows[0].source_page == 56
    assert rows[1].source_url == https_url
    assert rows[1].source_page == 49


def test_postgres_repository_rejects_unsafe_table_name() -> None:
    with pytest.raises(ValueError):
        PostgresFinancialRepository(
            "postgresql://localhost/rag",
            table_name="financials; DROP TABLE secrets;",
        )


def test_decimal_operating_margin_and_yoy_calculation() -> None:
    fy24 = FinancialRow(
        company="Northstar Components",
        year=2024,
        revenue=Decimal("400.00"),
        operating_profit=Decimal("60.00"),
        currency="USD",
        unit="millions",
    )
    fy25 = FinancialRow(
        company="Northstar Components",
        year=2025,
        revenue=Decimal("500.00"),
        operating_profit=Decimal("90.00"),
        currency="USD",
        unit="millions",
    )
    yoy = calculate_operating_margin_yoy(fy24, fy25)
    assert yoy.prior.operating_margin_pct == Decimal("15.00")
    assert yoy.current.operating_margin_pct == Decimal("18.00")
    assert yoy.margin_change_pct_points == Decimal("3.00")
    assert yoy.margin_change_bps == Decimal("300.0")
    assert yoy.revenue_change_abs == Decimal("100.00")
    assert yoy.revenue_change_pct == Decimal("25.00")
    assert yoy.operating_profit_change_abs == Decimal("30.00")
    assert yoy.operating_profit_change_pct == Decimal("50.00")

    summary = format_yoy_summary(yoy)
    assert "15.00%" in summary
    assert "18.00%" in summary
    assert "+3.00 percentage points (+300 bps)" in summary
    assert "revenue 400.00 USD millions" in format_financial_row(fy24)


def test_decimal_precision_and_zero_prior_profit() -> None:
    fy24 = FinancialRow(
        company="Northstar Components",
        year=2024,
        revenue=Decimal("300.00"),
        operating_profit=Decimal("0.00"),
        currency="USD",
        unit="millions",
    )
    fy25 = FinancialRow(
        company="Northstar Components",
        year=2025,
        revenue=Decimal("300.00"),
        operating_profit=Decimal("100.00"),
        currency="USD",
        unit="millions",
    )
    yoy = calculate_operating_margin_yoy(fy24, fy25)
    assert yoy.current.operating_margin_pct == Decimal("33.33")
    assert yoy.margin_change_bps == Decimal("3333.3")
    assert yoy.operating_profit_change_pct is None


def test_margin_validation_errors() -> None:
    zero_rev = FinancialRow(
        company="Northstar Components",
        year=2024,
        revenue=Decimal("0"),
        operating_profit=Decimal("10"),
        currency="USD",
        unit="millions",
    )
    with pytest.raises(ValueError, match="zero"):
        calculate_operating_margin(zero_rev)

    usd = FinancialRow(
        company="Northstar Components",
        year=2024,
        revenue=Decimal("100"),
        operating_profit=Decimal("10"),
        currency="USD",
        unit="millions",
    )
    eur = FinancialRow(
        company="Northstar Components",
        year=2025,
        revenue=Decimal("120"),
        operating_profit=Decimal("15"),
        currency="EUR",
        unit="millions",
    )
    with pytest.raises(ValueError, match="Currency mismatch"):
        calculate_operating_margin_yoy(usd, eur)


def test_build_financial_repository_selects_backend(tmp_path: Path) -> None:
    csv_settings = Settings(_env_file=None, demo_data_dir=tmp_path)
    assert isinstance(build_financial_repository(csv_settings), CsvFinancialRepository)

    pg_settings = Settings(
        _env_file=None,
        database_url="postgresql://user:pass@localhost/rag",
    )
    assert isinstance(build_financial_repository(pg_settings), PostgresFinancialRepository)
