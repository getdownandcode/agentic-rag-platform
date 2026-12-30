"""Read-only structured table query and exact Decimal calculation tools."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Any

from agentic_rag.parsers import parse_numeric_value
from agentic_rag.table_identifiers import is_identifier_column
from agentic_rag.table_units import UNIT_AGGREGATION_WARNING, compatible_units
from agentic_rag.workspace_store import WorkspaceStore

ALLOWED_FILTER_OPS = frozenset({"eq", "neq", "contains", "gt", "gte", "lt", "lte"})
ALLOWED_CALC_OPS = frozenset(
    {"sum", "avg", "mean", "min", "max", "count", "diff", "ratio", "pct_change"}
)
_COMPARE_OPS = frozenset({"diff", "ratio", "pct_change"})
_DECIMAL_PRECISION = 28
_PCT_QUANT = Decimal("0.01")
_RATIO_QUANT = Decimal("0.0001")
_AVG_QUANT = Decimal("0.0001")
_MAX_QUERY_LIMIT = 200


def format_decimal(value: Decimal | None, *, quantize: Decimal | None = None) -> str | None:
    """Format a Decimal without scientific notation or unnecessary trailing zeros."""
    if value is None:
        return None
    if quantize is not None:
        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            value = value.quantize(quantize, rounding=ROUND_HALF_UP)
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"", "-0"} else text


def _resolve_column(columns: Sequence[str], requested: str, *, allow_star: bool = False) -> str:
    candidate = requested.strip()
    if allow_star and candidate == "*":
        return "*"
    by_lower = {col.lower(): col for col in columns}
    resolved = by_lower.get(candidate.lower())
    if resolved is None:
        available = ", ".join(columns)
        raise ValueError(f"Column {requested!r} not found. Available columns: {available}.")
    return resolved


def _normalize_filter(
    raw_filter: Mapping[str, Any],
    columns: Sequence[str],
) -> tuple[str, str, Any]:
    col_raw = raw_filter.get("column")
    if not isinstance(col_raw, str) or not col_raw.strip():
        raise ValueError("Each filter must include a non-empty 'column' string.")
    column = _resolve_column(columns, col_raw)
    op = str(raw_filter.get("op", "eq")).strip().lower()
    if op not in ALLOWED_FILTER_OPS:
        allowed = ", ".join(sorted(ALLOWED_FILTER_OPS))
        raise ValueError(f"Unsupported filter op {op!r}. Allowed ops: {allowed}.")
    if "value" not in raw_filter:
        raise ValueError(f"Filter on column {column!r} must include a 'value'.")
    value = raw_filter["value"]
    if is_identifier_column(column):
        if op not in {"eq", "neq", "contains"} or not isinstance(value, str):
            raise ValueError(
                "Identifier filters require literal text with eq, neq or contains, "
                "preserving original case and leading zeros."
            )
    if op in {"gt", "gte", "lt", "lte"} and parse_numeric_value(value) is None:
        raise ValueError(f"Numeric filter op {op!r} requires a numeric value, got {value!r}.")
    return column, op, value


def _matches_filter(cell: Any, op: str, target: Any, *, lexical: bool = False) -> bool:
    cell_str = "" if cell is None else str(cell).strip()
    target_str = "" if target is None else str(target).strip()
    if lexical:
        if op == "eq":
            return cell_str == target_str
        if op == "neq":
            return cell_str != target_str
        return op == "contains" and target_str in cell_str

    if op == "contains":
        return target_str.lower() in cell_str.lower()

    cell_num = parse_numeric_value(cell_str)
    target_num = parse_numeric_value(target_str)

    if op == "eq":
        if cell_num is not None and target_num is not None:
            return cell_num == target_num
        return cell_str.lower() == target_str.lower()

    if op == "neq":
        if cell_num is not None and target_num is not None:
            return cell_num != target_num
        return cell_str.lower() != target_str.lower()

    if cell_num is None or target_num is None:
        return False
    if op == "gt":
        return cell_num > target_num
    if op == "gte":
        return cell_num >= target_num
    if op == "lt":
        return cell_num < target_num
    if op == "lte":
        return cell_num <= target_num
    return False


def _filter_rows(
    rows: Sequence[dict[str, Any]],
    columns: Sequence[str],
    filters: Sequence[Mapping[str, Any]] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not filters:
        return list(rows), []
    normalized = [_normalize_filter(f, columns) for f in filters]
    applied_specs = [{"column": col, "op": op, "value": val} for col, op, val in normalized]
    checks = [(col, op, val, is_identifier_column(col)) for col, op, val in normalized]
    matched = [
        row
        for row in rows
        if all(
            _matches_filter(row["data"].get(col, ""), op, val, lexical=lexical)
            for col, op, val, lexical in checks
        )
    ]
    return matched, applied_specs


def _compute_single_group(
    *,
    rows: Sequence[dict[str, Any]],
    op: str,
    column: str,
    compare_column: str | None,
) -> tuple[str | None, str, list[dict[str, Any]], list[str]]:
    warnings: list[str] = []
    if not rows:
        warnings.append("No rows matched the query filters.")
        return None, f"{op}({column}) [0 matching rows]", [], warnings

    if op == "count":
        if column == "*":
            count_val = len(rows)
            return (
                str(count_val),
                f"count(*) = {count_val}",
                list(rows),
                warnings,
            )
        used = [r for r in rows if str(r["data"].get(column, "")).strip() != ""]
        skipped = len(rows) - len(used)
        if skipped:
            warnings.append(f"Excluded {skipped} row(s) with blank {column!r}.")
        return (
            str(len(used)),
            f"count({column}) = {len(used)}",
            used,
            warnings,
        )

    if not compatible_units(rows, column, compare_column):
        return None, f"{op}({column}) [incompatible units]", [], [UNIT_AGGREGATION_WARNING]

    if op in _COMPARE_OPS:
        assert compare_column is not None
        left_vals: list[Decimal] = []
        right_vals: list[Decimal] = []
        used_rows: list[dict[str, Any]] = []
        skipped = 0
        for row in rows:
            lv = parse_numeric_value(row["data"].get(column))
            rv = parse_numeric_value(row["data"].get(compare_column))
            if lv is None or rv is None:
                skipped += 1
                continue
            left_vals.append(lv)
            right_vals.append(rv)
            used_rows.append(row)
        if skipped:
            warnings.append(
                f"Skipped {skipped} row(s) with non-numeric values in "
                f"{column!r} or {compare_column!r}."
            )
        if not used_rows:
            warnings.append(f"No numeric rows found for columns {column!r} and {compare_column!r}.")
            return None, f"{op}({column}, {compare_column}) [no numeric rows]", [], warnings

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            left_sum = sum(left_vals, Decimal("0"))
            right_sum = sum(right_vals, Decimal("0"))
            left_str = format_decimal(left_sum) or "0"
            right_str = format_decimal(right_sum) or "0"
            prefix = (
                f"{column} - {compare_column}"
                if len(used_rows) == 1
                else (f"sum({column}) - sum({compare_column})")
            )
            if op == "diff":
                res = left_sum - right_sum
                res_str = format_decimal(res)
                formula = f"{prefix} = {left_str} - {right_str} = {res_str}"
                return res_str, formula, used_rows, warnings
            if right_sum == 0:
                warnings.append(f"Cannot compute {op}: denominator ({compare_column}) is zero.")
                return (
                    None,
                    f"{op}({column}, {compare_column}) [division by zero]",
                    used_rows,
                    warnings,
                )
            if op == "ratio":
                res = left_sum / right_sum
                res_str = format_decimal(res, quantize=_RATIO_QUANT)
                ratio_expr = (
                    f"{column} / {compare_column}"
                    if len(used_rows) == 1
                    else f"sum({column}) / sum({compare_column})"
                )
                formula = f"{ratio_expr} = {left_str} / {right_str} = {res_str}"
                return res_str, formula, used_rows, warnings
            # pct_change
            res = ((left_sum - right_sum) / right_sum) * Decimal("100")
            res_str = format_decimal(res, quantize=_PCT_QUANT)
            pct_expr = (
                f"({column} - {compare_column}) / {compare_column} * 100"
                if len(used_rows) == 1
                else f"(sum({column}) - sum({compare_column})) / sum({compare_column}) * 100"
            )
            formula = f"{pct_expr} = ({left_str} - {right_str}) / {right_str} * 100 = {res_str}%"
            return res_str, formula, used_rows, warnings

    numeric_vals: list[Decimal] = []
    used_rows = []
    skipped = 0
    for row in rows:
        num = parse_numeric_value(row["data"].get(column))
        if num is None:
            skipped += 1
            continue
        numeric_vals.append(num)
        used_rows.append(row)
    if skipped:
        warnings.append(f"Skipped {skipped} row(s) with non-numeric values in {column!r}.")
    if not numeric_vals:
        warnings.append(f"No numeric values found in column {column!r}.")
        return None, f"{op}({column}) [no numeric values]", [], warnings

    with localcontext() as ctx:
        ctx.prec = _DECIMAL_PRECISION
        terms_preview = " + ".join(format_decimal(v) or "0" for v in numeric_vals[:10])
        if len(numeric_vals) > 10:
            terms_preview += f" + ... ({len(numeric_vals)} values)"
        if op == "sum":
            res = sum(numeric_vals, Decimal("0"))
            res_str = format_decimal(res)
            formula = f"sum({column}) = {terms_preview} = {res_str}"
            return res_str, formula, used_rows, warnings
        if op in {"avg", "mean"}:
            total = sum(numeric_vals, Decimal("0"))
            res = total / Decimal(len(numeric_vals))
            res_str = format_decimal(res, quantize=_AVG_QUANT)
            total_str = format_decimal(total) or "0"
            formula = f"{op}({column}) = ({terms_preview}) / {len(numeric_vals)} = {total_str} / {len(numeric_vals)} = {res_str}"
            return res_str, formula, used_rows, warnings
        if op == "min":
            res = min(numeric_vals)
            res_str = format_decimal(res)
            formula = f"min({column}) across {len(numeric_vals)} row(s) = {res_str}"
            return res_str, formula, used_rows, warnings
        # max
        res = max(numeric_vals)
        res_str = format_decimal(res)
        formula = f"max({column}) across {len(numeric_vals)} row(s) = {res_str}"
        return res_str, formula, used_rows, warnings


class WorkspaceTableEngine:
    """Strictly read-only CSV table query and exact Decimal calculation engine."""

    def __init__(self, store: WorkspaceStore) -> None:
        self.store = store

    def list_tables(
        self,
        workspace_id: str,
        document_ids: Sequence[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List ready structured tables within the workspace and optional document scope."""
        return self.store.list_tables(workspace_id, document_ids=document_ids)

    def _require_table(self, workspace_id: str, document_id: str) -> dict[str, Any]:
        schema = self.store.get_table_schema(workspace_id, document_id)
        if schema is None:
            raise ValueError(
                f"Table for document {document_id!r} was not found or is not ready "
                f"in workspace {workspace_id!r}."
            )
        return schema

    def query_rows(
        self,
        workspace_id: str,
        document_id: str,
        *,
        filters: Sequence[Mapping[str, Any]] | None = None,
        limit: int = 25,
    ) -> dict[str, Any]:
        """Return matching rows from a workspace CSV table using safe structured filters."""
        schema = self._require_table(workspace_id, document_id)
        columns: list[str] = schema["columns"]
        all_rows = self.store.get_table_rows(workspace_id, document_id)
        matched, applied_filters = _filter_rows(all_rows, columns, filters)
        safe_limit = max(1, min(int(limit), _MAX_QUERY_LIMIT))
        sliced = matched[:safe_limit]
        return {
            "document_id": schema["document_id"],
            "filename": schema["filename"],
            "columns": columns,
            "numeric_columns": schema["numeric_columns"],
            "total_rows": len(all_rows),
            "matched_rows": len(matched),
            "returned_rows": len(sliced),
            "filters": applied_filters,
            "rows": [{"row_number": row["row_number"], "values": row["data"]} for row in sliced],
        }

    def calculate(
        self,
        workspace_id: str,
        document_id: str,
        op: str,
        column: str,
        *,
        compare_column: str | None = None,
        group_by: str | None = None,
        filters: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Perform an exact Decimal calculation over a workspace CSV table."""
        normalized_op = op.strip().lower()
        if normalized_op not in ALLOWED_CALC_OPS:
            allowed = ", ".join(sorted(ALLOWED_CALC_OPS))
            raise ValueError(f"Unsupported operation {op!r}. Allowed operations: {allowed}.")

        schema = self._require_table(workspace_id, document_id)
        columns: list[str] = schema["columns"]
        resolved_col = _resolve_column(
            columns,
            column,
            allow_star=(normalized_op == "count"),
        )

        if normalized_op != "count" and is_identifier_column(resolved_col):
            raise ValueError("Identifier columns cannot be used as numeric measurements.")
        resolved_compare: str | None = None
        if normalized_op in _COMPARE_OPS:
            if not compare_column or not compare_column.strip():
                raise ValueError(f"Operation {normalized_op!r} requires 'compare_column'.")
            resolved_compare = _resolve_column(columns, compare_column)
            if is_identifier_column(resolved_compare):
                raise ValueError("Identifier columns cannot be used as numeric measurements.")

        resolved_group_by: str | None = None
        if group_by is not None and group_by.strip():
            resolved_group_by = _resolve_column(columns, group_by)

        all_rows = self.store.get_table_rows(workspace_id, document_id)
        matched_rows, applied_filters = _filter_rows(all_rows, columns, filters)

        result, formula, used_rows, warnings = _compute_single_group(
            rows=matched_rows,
            op=normalized_op,
            column=resolved_col,
            compare_column=resolved_compare,
        )

        groups: list[dict[str, Any]] | None = None
        if resolved_group_by is not None:
            # Standard categorical dimensions follow our case-insensitive
            # equality filters. Do not collapse case-sensitive identifiers or
            # arbitrary custom categories; retain the first source spelling.
            dimension = re.sub(r"[^a-z0-9]+", " ", resolved_group_by.lower()).strip()
            fold_case = dimension in {
                "env",
                "environment",
                "region",
                "status",
                "currency",
                "currency code",
                "country",
                "country code",
            }
            buckets: dict[tuple[bool, str], tuple[str, list[dict[str, Any]]]] = {}
            for row in matched_rows:
                raw_key = str(row["data"].get(resolved_group_by, "")).strip()
                identity = (bool(raw_key), raw_key.lower() if fold_case else raw_key)
                bucket = buckets.setdefault(identity, (raw_key or "(blank)", []))
                bucket[1].append(row)
            groups = []
            for key, bucket_rows in buckets.values():
                g_result, g_formula, g_used, g_warnings = _compute_single_group(
                    rows=bucket_rows,
                    op=normalized_op,
                    column=resolved_col,
                    compare_column=resolved_compare,
                )
                groups.append(
                    {
                        "group": key,
                        "result": g_result,
                        "formula": g_formula,
                        "count": len(g_used),
                        "warnings": g_warnings,
                    }
                )
                if result is None and g_result is not None:
                    used_rows.extend(g_used)

        payload: dict[str, Any] = {
            "document_id": schema["document_id"],
            "filename": schema["filename"],
            "operation": normalized_op,
            "column": resolved_col,
            "result": result,
            "formula": formula,
            "inputs": [
                {"row_number": row["row_number"], "values": row["data"]} for row in used_rows
            ],
            "groups": groups,
            "warnings": warnings,
        }
        if UNIT_AGGREGATION_WARNING in warnings:
            payload["blocked_reason"] = "incompatible_units"
        if resolved_compare is not None:
            payload["compare_column"] = resolved_compare
        if resolved_group_by is not None:
            payload["group_by"] = resolved_group_by
        if applied_filters:
            payload["filters"] = applied_filters
        return payload

    def compare_groups(
        self,
        workspace_id: str,
        document_id: str,
        op: str,
        column: str,
        *,
        group_column: str,
        group_a: str,
        group_b: str,
        filters: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Compare the sum of a numeric column across two values of a categorical column."""
        normalized_op = op.strip().lower()
        if normalized_op not in _COMPARE_OPS:
            allowed = ", ".join(sorted(_COMPARE_OPS))
            raise ValueError(f"Unsupported group comparison op {op!r}. Allowed: {allowed}.")

        schema = self._require_table(workspace_id, document_id)
        columns: list[str] = schema["columns"]
        resolved_col = _resolve_column(columns, column)
        resolved_group_col = _resolve_column(columns, group_column)
        if is_identifier_column(resolved_col):
            raise ValueError("Identifier columns cannot be used as numeric measurements.")
        lexical_groups = is_identifier_column(resolved_group_col)
        if lexical_groups and (not isinstance(group_a, str) or not isinstance(group_b, str)):
            raise ValueError("Identifier group selectors require literal text values.")
        group_a, group_b = str(group_a).strip(), str(group_b).strip()

        def group_key(value: Any) -> str:
            text = str(value).strip()
            return text if lexical_groups else text.lower()

        all_rows = self.store.get_table_rows(workspace_id, document_id)
        base_rows, applied_filters = _filter_rows(all_rows, columns, filters)

        rows_a = [
            r
            for r in base_rows
            if group_key(r["data"].get(resolved_group_col, "")) == group_key(group_a)
        ]
        rows_b = [
            r
            for r in base_rows
            if group_key(r["data"].get(resolved_group_col, "")) == group_key(group_b)
        ]
        if rows_a and rows_b and not compatible_units([*rows_a, *rows_b], resolved_col):
            return {
                "document_id": schema["document_id"],
                "filename": schema["filename"],
                "operation": normalized_op,
                "column": resolved_col,
                "group_by": resolved_group_col,
                "compare_groups": [group_a, group_b],
                **({"filters": applied_filters} if applied_filters else {}),
                "result": None,
                "formula": f"{normalized_op}({resolved_col}) [incompatible units]",
                "inputs": [],
                "groups": [],
                "warnings": [UNIT_AGGREGATION_WARNING],
                "blocked_reason": "incompatible_units",
            }
        sum_a_str, _, used_a, warn_a = _compute_single_group(
            rows=rows_a, op="sum", column=resolved_col, compare_column=None
        )
        sum_b_str, _, used_b, warn_b = _compute_single_group(
            rows=rows_b, op="sum", column=resolved_col, compare_column=None
        )
        warnings = list(dict.fromkeys([*warn_a, *warn_b]))
        combined_inputs = sorted(
            [*used_a, *used_b],
            key=lambda r: int(r["row_number"]),
        )
        if sum_a_str is None or sum_b_str is None:
            return {
                "document_id": schema["document_id"],
                "filename": schema["filename"],
                "operation": normalized_op,
                "column": resolved_col,
                "group_by": resolved_group_col,
                "compare_groups": [group_a, group_b],
                **({"filters": applied_filters} if applied_filters else {}),
                "result": None,
                "formula": (
                    f"{normalized_op}({resolved_col}: {group_a} vs {group_b}) [missing group rows]"
                ),
                "inputs": [
                    {"row_number": row["row_number"], "values": row["data"]}
                    for row in combined_inputs
                ],
                "groups": [],
                "warnings": warnings,
                **(
                    {"blocked_reason": "incompatible_units"}
                    if UNIT_AGGREGATION_WARNING in warnings
                    else {}
                ),
            }

        with localcontext() as ctx:
            ctx.prec = _DECIMAL_PRECISION
            val_a = Decimal(sum_a_str)
            val_b = Decimal(sum_b_str)
            a_fmt = format_decimal(val_a) or "0"
            b_fmt = format_decimal(val_b) or "0"
            label_a = f"sum({resolved_col} | {resolved_group_col}={group_a})"
            label_b = f"sum({resolved_col} | {resolved_group_col}={group_b})"

            if normalized_op == "diff":
                res = val_a - val_b
                res_str = format_decimal(res)
                formula = f"{label_a} - {label_b} = {a_fmt} - {b_fmt} = {res_str}"
            elif val_b == 0:
                warnings.append(f"Cannot compute {normalized_op}: denominator ({group_b}) is zero.")
                res_str = None
                formula = f"{normalized_op}({label_a}, {label_b}) [division by zero]"
            elif normalized_op == "ratio":
                res = val_a / val_b
                res_str = format_decimal(res, quantize=_RATIO_QUANT)
                formula = f"{label_a} / {label_b} = {a_fmt} / {b_fmt} = {res_str}"
            else:
                res = ((val_a - val_b) / val_b) * Decimal("100")
                res_str = format_decimal(res, quantize=_PCT_QUANT)
                formula = (
                    f"({label_a} - {label_b}) / {label_b} * 100 = "
                    f"({a_fmt} - {b_fmt}) / {b_fmt} * 100 = {res_str}%"
                )

        payload: dict[str, Any] = {
            "document_id": schema["document_id"],
            "filename": schema["filename"],
            "operation": normalized_op,
            "column": resolved_col,
            "group_by": resolved_group_col,
            "compare_groups": [group_a, group_b],
            "result": res_str,
            "formula": formula,
            "inputs": [
                {"row_number": row["row_number"], "values": row["data"]} for row in combined_inputs
            ],
            "groups": [
                {
                    "group": group_a,
                    "result": a_fmt,
                    "formula": f"{label_a} = {a_fmt}",
                    "count": len(used_a),
                    "warnings": warn_a,
                },
                {
                    "group": group_b,
                    "result": b_fmt,
                    "formula": f"{label_b} = {b_fmt}",
                    "count": len(used_b),
                    "warnings": warn_b,
                },
            ],
            "warnings": warnings,
        }
        if applied_filters:
            payload["filters"] = applied_filters
        return payload
