"""Infer deterministic structured-table query and calculation intents.

The functions inspect table metadata and scoped rows and return bounded tool
arguments. They do not run model inference, perform arithmetic, or synthesize
answers; WorkspaceAgent and its table engine retain those responsibilities.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

from agentic_rag.table_identifiers import explicit_identifier_values, is_identifier_column
from agentic_rag.workspace_retrieval import STOPWORDS, normalize_token
from agentic_rag.workspace_store import WorkspaceStore

_CLAUSE_SPLIT_RE = re.compile(
    r"\s*;\s+|\s*,\s+(?:and|while|whereas)\s+|"
    r"\s+and\s+(?=(?:what|which|how|when|where|who|why|find|compute|calculate|show|list)\b)",
    re.IGNORECASE,
)

_UNIT_SUFFIX_TOKENS = frozenset(
    {
        "usd",
        "eur",
        "gbp",
        "cad",
        "jpy",
        "pct",
        "percent",
        "percentage",
        "ms",
        "sec",
        "secs",
        "second",
        "seconds",
        "min",
        "mins",
        "minute",
        "minutes",
        "hr",
        "hrs",
        "hour",
        "hours",
        "day",
        "days",
        "month",
        "months",
        "year",
        "years",
        "thousand",
        "thousands",
        "million",
        "millions",
        "billion",
        "billions",
    }
)

_CALC_OP_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("pct_change", re.compile(r"\b(?:percent(?:age)?\s+change|pct\s+change|%\s*change)\b", re.I)),
    ("diff", re.compile(r"\b(?:difference|diff|minus|subtract|gap\s+between|variance)\b", re.I)),
    ("ratio", re.compile(r"\b(?:ratio|proportion|share\s+of|divided\s+by)\b", re.I)),
    ("avg", re.compile(r"\b(?:average|avg|mean)\b", re.I)),
    ("sum", re.compile(r"\b(?:sum|total|add\s+up|combined)\b", re.I)),
    ("min", re.compile(r"\b(?:minimum|min|lowest|smallest|cheapest)\b", re.I)),
    ("max", re.compile(r"\b(?:maximum|max|highest|largest|biggest)\b", re.I)),
    ("count", re.compile(r"\b(?:how\s+many|count|number\s+of)\b", re.I)),
]

_LIST_ROWS_RE = re.compile(r"\b(?:list|show|filter|display|rows?|entries|records?)\b", re.I)
_ROW_PROJECTION_RE = re.compile(
    r"\b(?:list|show|display|return|fetch|get)\b[^;\n]{0,240}"
    r"\b(?:rows?|records?|entries|entry)\b\s+(?:with|including|containing|and\s+(?:fields?|columns?))\b",
    re.IGNORECASE,
)
_AGGREGATE_REQUEST_RE = re.compile(
    r"\b(?:how\s+many|number\s+of|(?:and|then)\s+(?:calculate|compute|sum|count|average|find))\b",
    re.IGNORECASE,
)


def _normalize_col_text(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _detect_calc_ops(question: str) -> list[str]:
    found: list[tuple[int, str]] = []
    for op, pattern in _CALC_OP_PATTERNS:
        m = pattern.search(question)
        if m:
            found.append((m.start(), op))
    found.sort(key=lambda item: item[0])
    # Deduplicate while preserving question mention order.
    return list(dict.fromkeys(op for _, op in found))


def _match_columns_in_question(
    question: str,
    columns: Sequence[str],
) -> list[tuple[int, str]]:
    q_lower = _normalize_col_text(question)
    q_tokens = set(q_lower.split())
    q_norms = {normalize_token(q) for q in q_tokens}
    scored: list[tuple[int, int, str]] = []
    for col in columns:
        c_norm = _normalize_col_text(col)
        if not c_norm:
            continue
        pos = q_lower.find(c_norm)
        if pos != -1 and re.search(rf"\b{re.escape(c_norm)}\b", q_lower):
            scored.append((100 + len(c_norm), pos, col))
            continue
        c_tokens = [t for t in c_norm.split() if len(t) >= 2]
        if not c_tokens:
            continue
        c_norms = [normalize_token(t) for t in c_tokens]
        if all(nt in q_norms for nt in c_norms):
            scored.append((75 + len(c_norm), 0, col))
            continue
        core_tokens = [t for t in c_tokens if t not in _UNIT_SUFFIX_TOKENS]
        core_norms = [normalize_token(t) for t in core_tokens]
        if core_norms and all(nt in q_norms for nt in core_norms):
            pos_core = q_lower.find(core_tokens[0])
            scored.append((60 + len(" ".join(core_tokens)), max(0, pos_core), col))
            continue
        matched_core = [t for t, nt in zip(core_tokens, core_norms, strict=True) if nt in q_norms]
        if matched_core and len(core_tokens) >= 2 and len(matched_core) >= 1:
            # Partial match on meaningful core tokens (e.g., "cost" matching "monthly_cost_usd").
            # Skip generic single words like "monthly" unless paired with a stronger noun.
            ratio = len(matched_core) / len(core_tokens)
            pos_part = q_lower.find(matched_core[0])
            scored.append((int(35 * ratio) + len(matched_core[0]), max(0, pos_part), col))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [(s, col) for s, _, col in scored]


def _extract_row_filter_candidates(
    question: str,
    store: WorkspaceStore,
    workspace_id: str,
    table: dict[str, Any],
) -> dict[str, list[tuple[int, str]]]:
    """Return all distinct cell values mentioned in question, keyed by column with positions."""
    numeric_set = {c.lower() for c in table.get("numeric_columns", [])}
    q_lower = question.lower()
    rows = store.get_table_rows(workspace_id, table["document_id"], limit=150)
    by_col: dict[str, list[tuple[int, str]]] = {}
    for col in table.get("columns", []):
        identifier = is_identifier_column(col)
        if identifier and (literals := explicit_identifier_values(question, col)):
            by_col[col] = literals
            continue
        if col.lower() in numeric_set and not identifier:
            continue
        unique_vals: dict[str, str] = {}
        for row in rows:
            val = str(row["data"].get(col, "")).strip()
            if len(val) >= 2 and val.lower() not in STOPWORDS:
                unique_vals.setdefault(val if identifier else val.lower(), val)
        matches: list[tuple[int, str]] = []
        occupied: list[tuple[int, int]] = []
        for val_lower, original in sorted(unique_vals.items(), key=lambda kv: -len(kv[0])):
            m = re.search(
                rf"(?<![A-Za-z0-9]){re.escape(val_lower)}(?![A-Za-z0-9])",
                question if identifier else q_lower,
            )
            if not m:
                continue
            ms, me = m.span()
            if any(not (me <= os or ms >= oe) for os, oe in occupied):
                continue
            occupied.append((ms, me))
            matches.append((ms, original))
        if matches:
            matches.sort(key=lambda item: item[0])
            by_col[col] = matches
    return by_col


_TABLE_CUE_RE = re.compile(
    r"\b(?:rows?|csv|tables?|spreadsheets?|columns?|across\s+all)\b",
    re.IGNORECASE,
)


_RECORD_COUNT_RE = re.compile(
    r"\b(?:rows?|records?|entries|non[- ]?(?:empty|blank)\s+values?)\b", re.I
)
_EXPLICIT_COUNT_VERB_RE = re.compile(r"^\s*(?:please\s+)?count\b|\bcount\s*\(", re.I)
_COUNT_SUBJECT_RE = re.compile(r"\b(?:how\s+many|number\s+of|count\s+of)\s+([^?;,]{1,100})", re.I)


def _count_has_record_target(question: str, table: dict[str, Any]) -> bool:
    """A quantity question is not permission to count arbitrary matching CSV rows."""
    explicit = re.search(r"\bcount\s*\(\s*([^)]{1,100})\s*\)", question, re.I)
    if explicit:
        target = explicit.group(1).strip()
        return target == "*" or any(
            _normalize_col_text(target) == _normalize_col_text(c) for c in table["columns"]
        )
    if re.search(r"\b(?:row|record|entry)\s+count\b", question, re.I):
        return True
    match = _COUNT_SUBJECT_RE.search(question)
    if match is None:
        match = re.match(r"^\s*(?:please\s+)?count\s+([^?;,]{1,100})", question, re.I)
    if match is None:
        return False
    # Inspect the counted subject, before later qualifiers or another clause.
    subject = re.split(
        r"\b(?:in|for|from|with|across|come|does|do|was|were|are|is|and)\b",
        match.group(1),
        maxsplit=1,
        flags=re.I,
    )[0]
    if _RECORD_COUNT_RE.search(subject):
        return True
    subject_words = _normalize_col_text(subject).split()
    if not subject_words:
        return False
    # Use the counted noun, not any incidental modifier shared with a table.
    subject_noun = normalize_token(subject_words[-1])
    numeric = set(table.get("numeric_columns", []))
    if any(
        score >= 60 and col in numeric
        for score, col in _match_columns_in_question(subject, table["columns"])
    ):
        return False  # "how many units/credits" asks for the stored quantity.
    stem = _normalize_col_text(re.sub(r"\.[^.]+$", "", table["filename"]))
    entities = {
        normalize_token(t)
        for t in stem.split()
        if len(t) >= 3 and not t.isdigit() and t not in {"table", "data", "csv", "report"}
    }
    return subject_noun in entities or any(
        score >= 75
        and col not in numeric
        and subject_noun == normalize_token(_normalize_col_text(col).split()[-1])
        for score, col in _match_columns_in_question(subject, table["columns"])
    )


def _pick_best_table_for_question(
    question: str,
    tables: Sequence[dict[str, Any]],
    store: WorkspaceStore,
    workspace_id: str,
) -> dict[str, Any] | None:
    q_norm = _normalize_col_text(question)
    has_table_cue = bool(_TABLE_CUE_RE.search(question))
    best: tuple[int, dict[str, Any]] | None = None
    for table in tables:
        col_matches = _match_columns_in_question(question, table["columns"])
        exact_col_hit = any(score >= 75 for score, _ in col_matches)
        filename_stem = _normalize_col_text(re.sub(r"\.[^.]+$", "", table["filename"]))
        file_hit = bool(filename_stem and filename_stem in q_norm)
        filter_cands = _extract_row_filter_candidates(question, store, workspace_id, table)
        # A coincidental cell value alone does not establish the requested
        # table. A filename, strong schema match, explicit table cue or actual
        # record-count subject must also point to it.
        count_subject = "count" in _detect_calc_ops(question) and _count_has_record_target(
            question, table
        )
        if not (
            file_hit
            or exact_col_hit
            or count_subject
            or (has_table_cue and (col_matches or filter_cands))
        ):
            continue
        score = (
            sum(s for s, _ in col_matches)
            + (40 if file_hit else 0)
            + sum(len(v) for v in filter_cands.values()) * 35
            + (20 if count_subject and len(tables) == 1 else 0)
        )
        if score > 0 and (best is None or score > best[0]):
            best = (score, table)
    return best[1] if best is not None else None


def _detect_clause_table_intents(
    clause: str,
    table: dict[str, Any],
    store: WorkspaceStore,
    workspace_id: str,
    *,
    inherited_numeric_col: str | None = None,
    file_hit: bool = False,
) -> list[dict[str, Any]]:
    ops = _detect_calc_ops(clause)
    wants_rows = bool(_LIST_ROWS_RE.search(clause)) or any(
        explicit_identifier_values(clause, col) for col in table["columns"]
    )
    projection = _ROW_PROJECTION_RE.search(clause)
    if projection and not _AGGREGATE_REQUEST_RE.search(clause):
        # Names such as "node count" or "total cost" after a row field list are
        # attributes to display, not requests to aggregate the entire table.
        ops = _detect_calc_ops(clause[: projection.end()])
    if not ops and not wants_rows:
        return []

    columns: list[str] = table["columns"]
    numeric_cols = [col for col in table["numeric_columns"] if not is_identifier_column(col)]
    col_matches = _match_columns_in_question(clause, columns)
    num_matches = [(s, c) for s, c in col_matches if c in numeric_cols]
    filter_cands = _extract_row_filter_candidates(clause, store, workspace_id, table)
    # Single-value filters for non-group-comparison ops.
    single_filters = [
        {"column": col, "op": "eq", "value": vals[0][1]}
        for col, vals in filter_cands.items()
        if len(vals) == 1
    ]
    c_lower = _normalize_col_text(clause)
    group_by = next(
        (
            col
            for col in columns
            if col not in numeric_cols
            and re.search(
                rf"\b(?:grouped by|group by|by|per|for each)\s+{re.escape(_normalize_col_text(col))}\b",
                c_lower,
            )
        ),
        None,
    )
    intents: list[dict[str, Any]] = []

    if ops:
        for op in ops:
            if op in {"diff", "ratio", "pct_change"}:
                # 1) Same-column two-group comparison (e.g., us-east vs eu-central).
                group_pair = next(
                    ((col, vals) for col, vals in filter_cands.items() if len(vals) >= 2),
                    None,
                )
                target_num = (
                    num_matches[0][1]
                    if num_matches
                    else inherited_numeric_col
                    or (numeric_cols[0] if len(numeric_cols) == 1 else None)
                )
                if group_pair is not None and target_num is not None:
                    g_col, g_vals = group_pair
                    intents.append(
                        {
                            "tool": "calculate_from_table",
                            "document_id": table["document_id"],
                            "operation": op,
                            "column": target_num,
                            "group_column": g_col,
                            "group_a": g_vals[0][1],
                            "group_b": g_vals[1][1],
                            "filters": single_filters,
                        }
                    )
                    continue
                # 2) Two-column comparison (existing behavior).
                if len(num_matches) >= 2:
                    left_col, right_col = num_matches[0][1], num_matches[1][1]
                    pos0 = c_lower.find(_normalize_col_text(left_col))
                    pos1 = c_lower.find(_normalize_col_text(right_col))
                    if pos0 != -1 and pos1 != -1 and pos1 < pos0:
                        left_col, right_col = right_col, left_col
                    intents.append(
                        {
                            "tool": "calculate_from_table",
                            "document_id": table["document_id"],
                            "operation": op,
                            "column": left_col,
                            "compare_column": right_col,
                            "filters": single_filters,
                        }
                    )
                    continue
                continue

            if op == "count":
                if not _count_has_record_target(clause, table):
                    continue
                # Explicit column count counts nonempty values. Natural row
                # counts count records, not the numeric quantity in a cell.
                target_col = (
                    col_matches[0][1]
                    if (
                        col_matches
                        and _EXPLICIT_COUNT_VERB_RE.search(clause)
                        and not _RECORD_COUNT_RE.search(clause)
                    )
                    else "*"
                )
                intents.append(
                    {
                        "tool": "calculate_from_table",
                        "document_id": table["document_id"],
                        "operation": "count",
                        "column": target_col,
                        "filters": single_filters,
                        **({"group_by": group_by} if group_by else {}),
                    }
                )
                continue

            target_num = (
                num_matches[0][1]
                if num_matches
                else (
                    inherited_numeric_col
                    if inherited_numeric_col
                    else (
                        numeric_cols[0]
                        if (len(numeric_cols) == 1 and (file_hit or single_filters))
                        else None
                    )
                )
            )
            if target_num is not None:
                intents.append(
                    {
                        "tool": "calculate_from_table",
                        "document_id": table["document_id"],
                        "operation": op,
                        "column": target_num,
                        "filters": single_filters,
                        **({"group_by": group_by} if group_by else {}),
                    }
                )

    grouped_columns = {intent["column"] for intent in intents if "group_column" in intent}
    if grouped_columns and not re.search(r"\b(?:overall|grand total|across all)\b", clause, re.I):
        # A grouped comparison already returns each group's total.
        intents = [
            intent
            for intent in intents
            if intent["operation"] != "sum" or intent["column"] not in grouped_columns
        ]

    scalar_lookup = (
        "count" in ops
        and bool(single_filters)
        and any(score >= 60 for score, _ in num_matches)
        and not _count_has_record_target(clause, table)
    )
    if (
        not intents
        and (wants_rows or scalar_lookup)
        and (col_matches or single_filters or file_hit)
    ):
        intents.append(
            {
                "tool": "query_table_rows",
                "document_id": table["document_id"],
                "filters": single_filters,
                "limit": 25,
            }
        )
    return intents


def _detect_table_intents(
    question: str,
    tables: Sequence[dict[str, Any]],
    store: WorkspaceStore,
    workspace_id: str,
) -> list[dict[str, Any]]:
    if not tables:
        return []
    table = _pick_best_table_for_question(question, tables, store, workspace_id)
    if table is None:
        return []

    q_norm = _normalize_col_text(question)
    filename_stem = _normalize_col_text(re.sub(r"\.[^.]+$", "", table["filename"]))
    file_hit = bool(filename_stem and filename_stem in q_norm)

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(question) if c.strip()]
    if len(clauses) > 1:
        combined: list[dict[str, Any]] = []
        seen_sigs: set[str] = set()
        # Inherit the best-matching numeric column from the overall question if a
        # sub-clause only writes a short label like "cost" or omits the unit suffix.
        overall_num_matches = [
            c
            for _, c in _match_columns_in_question(question, table["columns"])
            if c in table["numeric_columns"]
        ]
        inherited_num = overall_num_matches[0] if overall_num_matches else None
        for clause in clauses:
            for intent in _detect_clause_table_intents(
                clause,
                table,
                store,
                workspace_id,
                inherited_numeric_col=inherited_num,
                file_hit=file_hit,
            ):
                sig = json.dumps(intent, sort_keys=True, default=str)
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    combined.append(intent)
        if combined:
            return combined

    return _detect_clause_table_intents(
        question,
        table,
        store,
        workspace_id,
        file_hit=file_hit,
    )


def _authoritative_table_intent(
    question: str, intents: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Choose only one unambiguous checked extremum or exact row projection."""
    if len(intents) != 1:
        return None
    intent = intents[0]
    if (
        intent["tool"] == "calculate_from_table"
        and intent.get("operation") in {"min", "max"}
        and not intent.get("group_by")
        and not intent.get("group_column")
    ):
        return intent
    if (
        intent["tool"] == "query_table_rows"
        and intent.get("filters")
        and _ROW_PROJECTION_RE.search(question)
        and not re.search(
            r"\b(?:substring|starts? with|begins? with|ends? with|partial|prefix|suffix|contains?)\b",
            question,
            re.I,
        )
    ):
        return intent
    return None


def _detect_table_intent(
    question: str,
    tables: Sequence[dict[str, Any]],
    store: WorkspaceStore,
    workspace_id: str,
) -> dict[str, Any] | None:
    intents = _detect_table_intents(question, tables, store, workspace_id)
    return intents[0] if intents else None
