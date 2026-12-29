"""Compare actual offline RAG results with a reviewed, pinned EvalGate report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare(baseline: dict, current: dict) -> tuple[set[str], set[str]]:
    for report in (baseline, current):
        if (
            report.get("adapter") != "offline_rag"
            or report.get("dataset_name") != "golden_harbordesk_15.jsonl"
            or report.get("judge_enabled") is not False
            or len(report.get("cases", [])) != 15
        ):
            raise ValueError("Expected an actual local offline RAG run of all 15 canonical cases.")
    expected = {row["case_id"]: row for row in baseline["cases"]}
    actual = {row["case_id"]: row for row in current["cases"]}
    if (
        len(expected) != 15
        or len(actual) != 15
        or set(actual) != set(expected)
        or any(actual[key]["question"] != expected[key]["question"] for key in expected)
    ):
        raise ValueError("Cannot compare reports with different cases/questions.")
    if any(type(row.get("passed")) is not bool for row in [*actual.values(), *expected.values()]):
        raise ValueError("Every case must have an explicit outcome.")
    failures = {key for key, row in actual.items() if not row["passed"]}
    regressions = {key for key in failures if expected[key]["passed"]}
    # Infrastructure errors are not the known retrieval defect.
    regressions.update(key for key, row in actual.items() if row.get("error"))
    prior_gates = {
        g["metric"]
        for g in baseline.get("gate_results", [])
        if g.get("required") and g.get("status") == "FAIL"
    }
    regressions.update(
        "gate:" + g["metric"]
        for g in current.get("gate_results", [])
        if g.get("required") and g.get("status") == "FAIL" and g["metric"] not in prior_gates
    )
    return failures, regressions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        failures, regressions = compare(
            json.loads(args.baseline.read_text()), json.loads(args.report.read_text())
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"EvalGate regression comparison failed: {exc}")
        return 2
    print(f"Actual offline full benchmark: {15 - len(failures)}/15 cases passed.")
    if failures:
        print(f"Absolute benchmark remains BLOCKED. Failed cases: {', '.join(sorted(failures))}.")
    if regressions:
        print(f"New regressions: {', '.join(sorted(regressions))}.")
        return 1
    print(
        "No new failing cases compared with the reviewed pinned baseline; existing failures are not reclassified as passes."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
