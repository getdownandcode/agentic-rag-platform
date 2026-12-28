"""Financial data repositories (Postgres and CSV fixtures) and Decimal margin math."""

from __future__ import annotations

import contextlib
import csv
from collections.abc import Callable, Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation, localcontext
from pathlib import Path
from typing import Any, Protocol

from agentic_rag.config import Settings, validate_sql_table_name
from agentic_rag.ingest import validate_source_url
from agentic_rag.models import (
    FinancialRow,
    OperatingMarginResult,
    OperatingMarginYoYResult,
)

REQUIRED_CSV_COLUMNS: tuple[str, ...] = (
    "company",
    "year",
    "revenue",
    "operating_profit",
    "currency",
    "unit",
)
_PCT_QUANT = Decimal("0.01")
_BPS_QUANT = Decimal("0.1")
_DECIMAL_PRECISION = 28


class FinancialRepository(Protocol):
    """Protocol for reading structured annual financial records."""

    def list_companies(self) -> list[str]: ...

    def get_financials(
        self,
        company: str | None = None,
        years: Sequence[int] | None = None,
    ) -> list[FinancialRow]: ...


def _parse_decimal(raw: Any, field_name: str) -> Decimal:
    if isinstance(raw, Decimal):
        value = raw
    elif isinstance(raw, bool):
        raise ValueError(f"{field_name} must be numeric, not boolean")
    else:
        try:
            value = Decimal(str(raw).strip())
        except (InvalidOperation, ValueError) as exc:
            raise ValueError(f"Invalid decimal value for {field_name}: {raw!r}") from exc
    if not value.is_finite():
        raise ValueError(f"{field_name} must be a finite decimal value")
    return value


def _parse_year(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError("year must be an integer, not boolean")
    try:
        year = int(str(raw).strip())
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid integer year: {raw!r}") from exc
    if year < 1900 or year > 2100:
        raise ValueError(f"Year out of supported range: {year}")
    return year


def _parse_optional_page(raw: Any) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise ValueError("source_page must be a positive integer, not boolean")
    text = str(raw).strip()
    if not text:
        return None
    try:
        page = int(text)
    except ValueError as exc:
        raise ValueError(f"Invalid integer source_page: {raw!r}") from exc
    if page < 1:
        raise ValueError(f"source_page must be positive: {page}")
    return page


def _parse_optional_source_url(raw: Any, default: str | None) -> str | None:
    if raw is None:
        return default
    if isinstance(raw, str) and not raw.strip():
        return default
    validated = validate_source_url(raw)
    if not validated.startswith(("/", "https://")):
        raise ValueError("source_url must be an HTTPS URL or a root-relative path.")
    return validated


def _quote_table_identifier(table_name: str) -> str:
    validated = validate_sql_table_name(table_name)
    return ".".join(f'"{part}"' for part in validated.split("."))


def _format_bps(value: Decimal) -> str:
    if value == value.to_integral_value():
        return f"{int(value):+d}"
    return f"{value:+.1f}"


def _format_amount(value: Decimal) -> str:
    """Format Decimal with at least 2 decimal places without rounding finer precision."""
    if value == value.quantize(_PCT_QUANT, rounding=ROUND_HALF_UP):
        return f"{value:.2f}"
    return format(value.normalize(), "f")


class CsvFinancialRepository:
    """Read-only repository backed by data/demo/financials.csv."""

    def __init__(
        self,
        csv_path: Path,
        *,
        source_url: str = "/demo/financials.csv",
    ) -> None:
        self.csv_path = Path(csv_path)
        self.source_url = source_url

    def _load_all(self) -> list[FinancialRow]:
        if not self.csv_path.is_file():
            raise FileNotFoundError(f"Financial CSV fixture not found: {self.csv_path}")

        rows: list[FinancialRow] = []
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = tuple(name.strip() for name in (reader.fieldnames or ()))
            missing = [col for col in REQUIRED_CSV_COLUMNS if col not in fieldnames]
            if missing:
                raise ValueError(f"Financial CSV missing required columns: {', '.join(missing)}")

            for raw_row in reader:
                if not any((v or "").strip() for v in raw_row.values()):
                    continue
                company = (raw_row.get("company") or "").strip()
                currency = (raw_row.get("currency") or "").strip()
                unit = (raw_row.get("unit") or "").strip()
                if not company or not currency or not unit:
                    raise ValueError(
                        "Financial CSV rows must include non-empty company, currency, and unit"
                    )
                rows.append(
                    FinancialRow(
                        company=company,
                        year=_parse_year(raw_row.get("year")),
                        revenue=_parse_decimal(raw_row.get("revenue"), "revenue"),
                        operating_profit=_parse_decimal(
                            raw_row.get("operating_profit"), "operating_profit"
                        ),
                        currency=currency,
                        unit=unit,
                        source_url=_parse_optional_source_url(
                            raw_row.get("source_url"), self.source_url
                        ),
                        source_page=_parse_optional_page(raw_row.get("source_page")),
                    )
                )

        rows.sort(key=lambda r: (r.company.lower(), r.year))
        return rows

    def list_companies(self) -> list[str]:
        seen: dict[str, str] = {}
        for row in self._load_all():
            seen.setdefault(row.company.lower(), row.company)
        return sorted(seen.values(), key=str.lower)

    def get_financials(
        self,
        company: str | None = None,
        years: Sequence[int] | None = None,
    ) -> list[FinancialRow]:
        company_key = company.strip().lower() if company and company.strip() else None
        year_set = set(years) if years else None
        result: list[FinancialRow] = []
        for row in self._load_all():
            if company_key is not None and row.company.lower() != company_key:
                continue
            if year_set is not None and row.year not in year_set:
                continue
            result.append(row)
        return result


class PostgresFinancialRepository:
    """Read-only repository executing parameterized SQL queries against PostgreSQL."""

    def __init__(
        self,
        database_url: str,
        *,
        table_name: str = "financials",
        connect: Callable[[], Any] | None = None,
    ) -> None:
        if not database_url.strip():
            raise ValueError("database_url must be non-empty")
        self._database_url = database_url.strip()
        self.table_name = validate_sql_table_name(table_name)
        self._quoted_table = _quote_table_identifier(self.table_name)
        self._connect_override = connect
        self.source_url = None

    def _open_connection(self) -> Any:
        if self._connect_override is not None:
            return self._connect_override()
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for Postgres financial reads; "
                "install psycopg or clear RAG_DATABASE_URL to use CSV fixtures."
            ) from exc
        return psycopg.connect(
            self._database_url,
            connect_timeout=5,
            options="-c default_transaction_read_only=on -c statement_timeout=5000",
        )

    def list_companies(self) -> list[str]:
        sql = f"SELECT DISTINCT company FROM {self._quoted_table} ORDER BY company ASC LIMIT 1000"
        with contextlib.closing(self._open_connection()) as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
                rows = cur.fetchall()
        return [str(row[0]).strip() for row in rows if row and str(row[0]).strip()]

    def get_financials(
        self,
        company: str | None = None,
        years: Sequence[int] | None = None,
    ) -> list[FinancialRow]:
        clauses: list[str] = []
        params: list[Any] = []

        if company and company.strip():
            clauses.append("LOWER(company) = LOWER(%s)")
            params.append(company.strip())
        if years:
            clauses.append("year = ANY(%s)")
            params.append(list(years))

        where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            "SELECT company, year, revenue, operating_profit, currency, unit, "
            "to_jsonb(financials_row)->>'source_url' AS source_url, "
            "to_jsonb(financials_row)->>'source_page' AS source_page "
            f"FROM {self._quoted_table} AS financials_row{where_sql} "
            "ORDER BY year DESC, company ASC LIMIT 100"
        )

        with contextlib.closing(self._open_connection()) as conn:
            with conn.cursor() as cur:
                cur.execute(sql, tuple(params))
                db_rows = cur.fetchall()

        results: list[FinancialRow] = []
        for record in db_rows:
            if len(record) == 6:
                rec_company, rec_year, rec_rev, rec_op, rec_currency, rec_unit = record
                rec_source_url: Any = None
                rec_source_page: Any = None
            elif len(record) == 8:
                (
                    rec_company,
                    rec_year,
                    rec_rev,
                    rec_op,
                    rec_currency,
                    rec_unit,
                    rec_source_url,
                    rec_source_page,
                ) = record
            else:
                raise ValueError(
                    f"Expected 6 or 8 columns from financials table, got {len(record)}"
                )
            results.append(
                FinancialRow(
                    company=str(rec_company).strip(),
                    year=_parse_year(rec_year),
                    revenue=_parse_decimal(rec_rev, "revenue"),
                    operating_profit=_parse_decimal(rec_op, "operating_profit"),
                    currency=str(rec_currency).strip(),
                    unit=str(rec_unit).strip(),
                    source_url=_parse_optional_source_url(rec_source_url, self.source_url),
                    source_page=_parse_optional_page(rec_source_page),
                )
            )
        return results


def build_financial_repository(settings: Settings) -> FinancialRepository:
    """Build Postgres repository when RAG_DATABASE_URL is configured, else CSV fixture."""
    if settings.database_url:
        return PostgresFinancialRepository(
            settings.database_url,
            table_name=settings.financials_table,
        )
    return CsvFinancialRepository(
        settings.demo_data_dir / "financials.csv",
        source_url="/demo/financials.csv",
    )


def calculate_operating_margin(row: FinancialRow) -> OperatingMarginResult:
    """Compute exact Decimal operating margin for a single financial row."""
    if row.revenue == 0:
        raise ValueError(
            f"Cannot compute operating margin for {row.company} FY{row.year}: revenue is zero"
        )
    if row.revenue < 0:
        raise ValueError(
            f"Cannot compute operating margin for {row.company} FY{row.year}: revenue is negative"
        )

    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PRECISION
        ratio = row.operating_profit / row.revenue
        pct = (ratio * Decimal("100")).quantize(_PCT_QUANT, rounding=ROUND_HALF_UP)

    return OperatingMarginResult(
        company=row.company,
        year=row.year,
        revenue=row.revenue,
        operating_profit=row.operating_profit,
        currency=row.currency,
        unit=row.unit,
        operating_margin_ratio=ratio,
        operating_margin_pct=pct,
    )


def calculate_operating_margin_yoy(
    prior_row: FinancialRow,
    current_row: FinancialRow,
) -> OperatingMarginYoYResult:
    """Compute exact Decimal year-over-year operating margin change between two years."""
    if prior_row.company.lower() != current_row.company.lower():
        raise ValueError(
            f"Cannot compare different companies: {prior_row.company} vs {current_row.company}"
        )
    if prior_row.currency.lower() != current_row.currency.lower():
        raise ValueError(f"Currency mismatch: {prior_row.currency} vs {current_row.currency}")
    if prior_row.unit.lower() != current_row.unit.lower():
        raise ValueError(f"Unit mismatch: {prior_row.unit} vs {current_row.unit}")
    if prior_row.year >= current_row.year:
        raise ValueError(
            f"prior_row.year ({prior_row.year}) must be earlier than "
            f"current_row.year ({current_row.year})"
        )

    prior = calculate_operating_margin(prior_row)
    current = calculate_operating_margin(current_row)

    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PRECISION
        delta_ratio = current.operating_margin_ratio - prior.operating_margin_ratio
        margin_change_pp = (delta_ratio * Decimal("100")).quantize(
            _PCT_QUANT, rounding=ROUND_HALF_UP
        )
        margin_change_bps = (delta_ratio * Decimal("10000")).quantize(
            _BPS_QUANT, rounding=ROUND_HALF_UP
        )

        revenue_change_abs = current.revenue - prior.revenue
        revenue_change_pct = (
            ((revenue_change_abs / prior.revenue) * Decimal("100")).quantize(
                _PCT_QUANT, rounding=ROUND_HALF_UP
            )
            if prior.revenue != 0
            else None
        )

        op_change_abs = current.operating_profit - prior.operating_profit
        op_change_pct = (
            ((op_change_abs / abs(prior.operating_profit)) * Decimal("100")).quantize(
                _PCT_QUANT, rounding=ROUND_HALF_UP
            )
            if prior.operating_profit != 0
            else None
        )

    return OperatingMarginYoYResult(
        company=current.company,
        prior_year=prior.year,
        current_year=current.year,
        prior=prior,
        current=current,
        margin_change_pct_points=margin_change_pp,
        margin_change_bps=margin_change_bps,
        revenue_change_abs=revenue_change_abs,
        revenue_change_pct=revenue_change_pct,
        operating_profit_change_abs=op_change_abs,
        operating_profit_change_pct=op_change_pct,
    )


def format_financial_row(row: FinancialRow) -> str:
    """Format a financial row deterministically for evidence text and exact quoting."""
    return (
        f"{row.company} FY{row.year}: revenue {_format_amount(row.revenue)} "
        f"{row.currency} {row.unit}, "
        f"operating profit {_format_amount(row.operating_profit)} "
        f"{row.currency} {row.unit}."
    )


def format_margin_summary(result: OperatingMarginResult) -> str:
    """Format a single-year operating margin calculation deterministically."""
    return (
        f"{result.company} FY{result.year} operating margin is "
        f"{result.operating_margin_pct:.2f}% "
        f"({_format_amount(result.operating_profit)} / {_format_amount(result.revenue)} "
        f"{result.currency} {result.unit})."
    )


def format_yoy_summary(result: OperatingMarginYoYResult) -> str:
    """Format a YoY operating margin comparison deterministically."""
    bps_text = _format_bps(result.margin_change_bps)
    parts = [
        f"{result.company} operating margin moved from "
        f"{result.prior.operating_margin_pct:.2f}% in FY{result.prior_year} "
        f"({_format_amount(result.prior.operating_profit)} / "
        f"{_format_amount(result.prior.revenue)} "
        f"{result.prior.currency} {result.prior.unit}) to "
        f"{result.current.operating_margin_pct:.2f}% in FY{result.current_year} "
        f"({_format_amount(result.current.operating_profit)} / "
        f"{_format_amount(result.current.revenue)} "
        f"{result.current.currency} {result.current.unit}), "
        f"a change of {result.margin_change_pct_points:+.2f} percentage points "
        f"({bps_text} bps)."
    ]
    if result.revenue_change_pct is not None:
        rev_sign = "+" if result.revenue_change_abs >= 0 else ""
        parts.append(
            f" Revenue changed by {rev_sign}{_format_amount(result.revenue_change_abs)} "
            f"{result.current.currency} {result.current.unit} "
            f"({result.revenue_change_pct:+.2f}%)."
        )
    if result.operating_profit_change_pct is not None:
        op_sign = "+" if result.operating_profit_change_abs >= 0 else ""
        parts.append(
            f" Operating profit changed by "
            f"{op_sign}{_format_amount(result.operating_profit_change_abs)} "
            f"{result.current.currency} {result.current.unit} "
            f"({result.operating_profit_change_pct:+.2f}%)."
        )
    return "".join(parts)
