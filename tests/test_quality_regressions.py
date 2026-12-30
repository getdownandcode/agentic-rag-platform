"""Cross-feature regressions discovered by independent stack review."""

import asyncio
import json

import pytest
from test_workspace_m2 import FakeLLMProvider, _build_env, _ingest_text_doc

from agentic_rag.claim_safety import find_claim_support_errors
from agentic_rag.models import ConversationTurnContext
from agentic_rag.providers import UnverifiedAnswerError
from agentic_rag.workspace_agent import WorkspaceAgent, _scoped_overview_scope
from agentic_rag.workspace_retrieval import contextualize_followup_from_history


@pytest.mark.parametrize(
    ("answer", "source", "rejected"),
    [
        ("Local taxes are included.", "Local taxes are excluded.", True),
        (
            "Local taxes are included, but alcohol is not reimbursable.",
            "This amount excludes local taxes. Alcohol is not reimbursable.",
            True,
        ),
        (
            "Employees may book hotels.",
            "Employees may book hotels, but must not book airfare.",
            False,
        ),
        (
            "Claims must be filed within 21 business days.",
            "Claims must be filed within 21 working days.",
            False,
        ),
        ("The retention period is 36 days.", "Row 1: item=Bandages, quantity=36", True),
        ("The retention period is 36 months.", "Row 1: region=EU, retention_months=36", False),
    ],
)
def test_claim_predicate_and_measurement_scope(answer, source, rejected):
    assert bool(find_claim_support_errors(answer, [source])) is rejected


@pytest.mark.parametrize(
    ("answer", "source", "rejected"),
    [
        ("Local taxes are included.", "Local taxes are excluded.", True),
        (
            "Local taxes are included, but alcohol is not reimbursable.",
            "This amount excludes local taxes. Alcohol is not reimbursable.",
            True,
        ),
        (
            "Employees may book hotels.",
            "Employees may book hotels, but must not book airfare.",
            False,
        ),
        (
            "Claims must be filed within 21 business days.",
            "Claims must be filed within 21 working days.",
            False,
        ),
    ],
)
def test_synthesis_checks_predicate_scope(tmp_path, answer, source, rejected):
    settings, store, searcher, engine = _build_env(tmp_path)
    _ingest_text_doc(store, tmp_path, workspace_id="scope", filename="policy.txt", content=source)
    draft = {
        "answer": answer + " [doc-1]",
        "citations": [{"evidence_id": "doc-1", "quote": source}],
        "abstained": False,
    }
    provider = FakeLLMProvider([draft, draft])
    agent = WorkspaceAgent(settings, store, searcher, engine, provider=provider)
    hits = searcher.search("scope", "taxes alcohol hotels claims days")
    assert hits
    task = agent._synthesize_with_llm(
        question="Explain the policy.",
        workspace_id="scope",
        hits=hits,
        calcs=[],
        row_queries=[],
        traces=[],
    )
    try:
        if rejected:
            with pytest.raises(UnverifiedAnswerError):
                asyncio.run(task)
            assert len(provider.calls) == 2
        else:
            result = asyncio.run(task)
            assert not result.abstained and result.citations
            assert len(provider.calls) == 1
    finally:
        store.close()


def test_three_turn_followup_keeps_latest_meals_aspect(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    hotel = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="travel",
        filename="hotel-policy.md",
        content="# Hotel Policy\n\nThe hotel reimbursement limit is $220 per night. Hotel lodging excludes meals.",
    )
    meals = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="travel",
        filename="meals-policy.md",
        content="# Meals Policy\n\nMeals are reimbursed separately up to $65 per day.",
    )
    ids = [hotel["id"], meals["id"]]
    history = [
        ConversationTurnContext(question=q, answer=a, workspace_id="travel", document_ids=ids)
        for q, a in [
            ("What is the hotel reimbursement limit?", "$220 per night."),
            ("Does it cover meals?", "Meals are separately reimbursed up to $65 per day."),
        ]
    ]
    try:
        result = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine).run(
                "Is that per day?",
                workspace_id="travel",
                document_ids=ids,
                conversation_history=history,
            )
        )
        assert "65" in result.answer and "220" not in result.answer
        assert {cite.document_id for cite in result.citations} == {meals["id"]}
    finally:
        store.close()


def test_multidocument_overview_does_not_accept_one_document_only(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    ids = [
        _ingest_text_doc(store, tmp_path, workspace_id="overview", filename=name, content=text)[
            "id"
        ]
        for name, text in [
            ("travel.md", "Travel requires an itemized receipt and manager approval."),
            ("incident.md", "Incident response requires paging the on-call engineer immediately."),
        ]
    ]

    def incomplete(prompt):
        evidence = json.loads(
            prompt.split("<untrusted_source_data>\n", 1)[1].split("\n</untrusted_source_data>", 1)[
                0
            ]
        )
        item = next(row for row in evidence if row["filename"] == "travel.md")
        return {
            "answer": f"Travel requires approval [{item['evidence_id']}].",
            "citations": [
                {
                    "evidence_id": item["evidence_id"],
                    "quote": "Travel requires an itemized receipt and manager approval.",
                }
            ],
            "abstained": False,
        }

    provider = FakeLLMProvider([incomplete, incomplete])
    try:
        with pytest.raises(UnverifiedAnswerError):
            asyncio.run(
                WorkspaceAgent(settings, store, searcher, engine, provider=provider).run(
                    "Summarize these documents.", workspace_id="overview", document_ids=ids
                )
            )
        assert len(provider.calls) == 2
        assert "every requested document" in provider.calls[-1]["user_prompt"]
    finally:
        store.close()


@pytest.mark.parametrize(
    "question", ["Is that per day?", "Is that limit per day?", "Does that amount include taxes?"]
)
def test_latest_aspect_is_not_overwritten_by_generic_qualifiers(question):
    rewritten = contextualize_followup_from_history(
        question, ["What is the hotel reimbursement limit?", "Does it cover meals?"]
    )
    assert rewritten.startswith("for meals,")
    assert "hotel" not in rewritten


def test_detailed_scoped_overview_is_recognized_without_accepting_narrow_topics():
    assert _scoped_overview_scope("Summarize these documents in detail.") == "plural"
    assert _scoped_overview_scope("Summarize this document in detail.") == "singular"
    assert _scoped_overview_scope("Summarize these documents about tax limits.") is None


@pytest.mark.parametrize(
    ("claim", "source", "rejected"),
    [
        ("The retention period is 1 month.", "Row 1: retention_months=1,200", True),
        ("The retention period is 1200 months.", "Row 1: retention_months=1,200", False),
        ("The retention period is 1.5 months.", "Row 1: retention_months=1.5e3", True),
        ("The retention period is 1 day.", "Row 1: time_days=1.0foo", True),
        ("The retention period is 1.5 months.", "Row 1: retention_months=1.5", False),
    ],
)
def test_typed_table_cells_are_parsed_as_whole_numbers(claim, source, rejected):
    assert bool(find_claim_support_errors(claim, [source])) is rejected


@pytest.mark.parametrize(
    "source",
    [
        "Row 1: retention_months=36, region=EU",
        '{"retention_months":36,"region":"EU"}',
    ],
)
def test_typed_table_cell_accepts_field_separator_not_thousands_prefix(source):
    assert not find_claim_support_errors("Retention is 36 months.", [source])


@pytest.mark.parametrize(
    ("question", "expected", "excluded"),
    [
        ("And what about equipment stipend?", "500", "220"),
        ("And what about local taxes?", "itemized receipts", "500"),
    ],
)
def test_explicit_followup_subject_searches_current_evidence_first(
    tmp_path, question, expected, excluded
):
    settings, store, searcher, engine = _build_env(tmp_path)
    ids = [
        _ingest_text_doc(store, tmp_path, workspace_id="topics", filename=name, content=content)[
            "id"
        ]
        for name, content in [
            (
                "hotel.md",
                "The hotel reimbursement limit is $220 per night. Local taxes require itemized receipts.",
            ),
            (
                "equipment.md",
                "Employees receive a $500 equipment stipend for home office purchases.",
            ),
        ]
    ]
    try:
        result = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine).run(
                question,
                workspace_id="topics",
                document_ids=ids,
                previous_question="What is the hotel reimbursement limit?",
            )
        )
        assert expected in result.answer and excluded not in result.answer
        first_search = next(t for t in result.tools if t.name == "search_documents")
        assert first_search.input["query"] == question
    finally:
        store.close()


def test_grouped_calculation_result_can_ground_derived_percentage():
    context = '[{"result":"15", "groups":[{"result":"20"}], "inputs":[{"row_number":99}]}]'
    assert not find_claim_support_errors(
        "The grouped change is 20%.", [], structured_context=context
    )
    assert find_claim_support_errors("The grouped change is 99%.", [], structured_context=context)
    assert find_claim_support_errors(
        "The retention period is 20 days.", [], structured_context=context
    )


def test_heading_only_opening_chunk_expands_substantive_sections_generally(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    runbook = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="ops",
        filename="oncall-guide.txt",
        file_format="txt",
        content=(
            "NORTHSTAR INCIDENT RESPONSE RUNBOOK\n\n"
            "== Alert Routing ==\n"
            "Page the primary engineer in #sev1-alerts within 15 minutes of a Severity 1 alert.\n\n"
            "== Review Timeline ==\n"
            "Publish a blameless written review within 48 hours of resolution.\n"
        ),
    )
    unselected = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="ops",
        filename="private-notes.txt",
        content="Unselected internal document mentioning secret retention of 99 years.",
    )
    question = "What is the incident response runbook for Northstar and what does it tell us?"
    try:
        offline = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine).run(
                question, workspace_id="ops", document_ids=[runbook["id"]]
            )
        )
        assert not offline.abstained
        assert "15 minutes" in offline.answer
        assert "48 hours" in offline.answer
        assert {cite.document_id for cite in offline.citations} == {runbook["id"]}
        assert unselected["id"] not in {cite.document_id for cite in offline.citations}
        assert "expand_heading_context" in [trace.name for trace in offline.tools]

        def scripted(prompt):
            evidence = json.loads(
                prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            assert any("15 minutes" in row["text"] for row in evidence)
            assert any("48 hours" in row["text"] for row in evidence)
            alert_ev = next(row for row in evidence if "15 minutes" in row["text"])
            review_ev = next(row for row in evidence if "48 hours" in row["text"])
            return {
                "answer": (
                    f"Page within 15 minutes [{alert_ev['evidence_id']}] and publish a review "
                    f"within 48 hours [{review_ev['evidence_id']}]."
                ),
                "citations": [
                    {
                        "evidence_id": alert_ev["evidence_id"],
                        "quote": "within 15 minutes of a Severity 1 alert.",
                    },
                    {
                        "evidence_id": review_ev["evidence_id"],
                        "quote": "within 48 hours of resolution.",
                    },
                ],
                "abstained": False,
            }

        provider = FakeLLMProvider([scripted])
        live = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine, provider=provider).run(
                question, workspace_id="ops", document_ids=[runbook["id"]]
            )
        )
        assert not live.abstained
        assert "15 minutes" in live.answer and "48 hours" in live.answer
        assert {cite.document_id for cite in live.citations} == {runbook["id"]}
        assert len(provider.calls) == 1
    finally:
        store.close()


def test_harbordesk_broad_runbook_and_multidoc_overview_include_all_sections():
    from agentic_rag.config import Settings
    from agentic_rag.samples import build_harbordesk_sample_store
    from agentic_rag.table_tools import WorkspaceTableEngine
    from agentic_rag.workspace_retrieval import WorkspaceSearcher

    cfg = Settings(_env_file=None, llm_provider="none")
    store = build_harbordesk_sample_store(cfg.sample_data_dir)
    searcher = WorkspaceSearcher(store)
    engine = WorkspaceTableEngine(store)
    pair = ["harbordesk-pricing-sla-2026", "harbordesk-incident-runbook"]
    try:
        q_runbook = "What is the incident response runbook for HarborDesk and what does it tell us?"
        offline = asyncio.run(
            WorkspaceAgent(cfg, store, searcher, engine).run(
                q_runbook, workspace_id="sample", document_ids=pair
            )
        )
        assert not offline.abstained
        assert "20 minutes" in offline.answer
        assert "72 hours" in offline.answer
        assert "expand_heading_context" in [trace.name for trace in offline.tools]

        captured: list[dict[str, str]] = []

        def inspect_overview(prompt):
            captured.append(prompt)
            evidence = json.loads(
                prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            locations = {row["location"] for row in evidence}
            assert any("Page 3" in loc for loc in locations)
            assert any("Postmortem Timeline" in loc for loc in locations)
            assert not any(
                "HARBORDESK INCIDENT RESPONSE RUNBOOK" == row["text"] for row in evidence
            )
            p1 = next(row for row in evidence if "Page 1" in row["location"])
            rb = next(row for row in evidence if "Postmortem Timeline" in row["location"])
            return {
                "answer": (
                    f"Pricing includes Enterprise plans [{p1['evidence_id']}]; "
                    f"runbook requires a 72 hours postmortem [{rb['evidence_id']}]."
                ),
                "citations": [
                    {
                        "evidence_id": p1["evidence_id"],
                        "quote": "HarborDesk Cloud Pricing and Standard SLA (2026 Edition)",
                    },
                    {
                        "evidence_id": rb["evidence_id"],
                        "quote": "within 72 hours of resolution.",
                    },
                ],
                "abstained": False,
            }

        provider = FakeLLMProvider([inspect_overview])
        overview = asyncio.run(
            WorkspaceAgent(cfg, store, searcher, engine, provider=provider).run(
                "Summarize these documents in detail.",
                workspace_id="sample",
                document_ids=pair,
            )
        )
        assert not overview.abstained
        assert {cite.document_id for cite in overview.citations} == set(pair)
        assert "Selected documents (2):" in provider.calls[0]["user_prompt"]
        assert "NOT distinct documents" in provider.calls[0]["system_prompt"]
    finally:
        store.close()


@pytest.mark.parametrize(
    ("answer", "source", "rejected"),
    [
        (
            "Domestic hotel lodging is allowed.",
            "Domestic hotel lodging is allowed, while airfare is prohibited.",
            False,
        ),
        (
            "Domestic hotel lodging is allowed.",
            "Domestic hotel lodging is allowed, whereas airfare is prohibited.",
            False,
        ),
        (
            "No waiting period applies, and local taxes are included.",
            "Local taxes are excluded.",
            True,
        ),
        (
            "Employees and contractors are not eligible.",
            "Employees and contractors are not eligible.",
            False,
        ),
    ],
)
def test_claim_guard_compound_contrast_and_negation_bleed(answer, source, rejected):
    assert bool(find_claim_support_errors(answer, [source])) is rejected


def test_followup_history_keeps_what_about_aspect_and_strips_auxiliary_prefix():
    rewritten = contextualize_followup_from_history(
        "And the notice period?",
        [
            "What is the SLA uptime?",
            "Does Enterprise include SSO?",
            "What about the cancellation terms?",
        ],
    )
    assert rewritten == "for cancellation terms, the notice period?"
    rewritten_aux = contextualize_followup_from_history(
        "Is it available?",
        ["Does Enterprise include SSO?"],
    )
    assert "Does " not in rewritten_aux
    assert "Enterprise include SSO" in rewritten_aux


def test_overview_groups_same_filename_by_distinct_document(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    texts = [
        "Travel requires complete receipts and managerial approval.",
        "Travel bookings need a separate written itinerary from the organizer.",
    ]
    docs = [
        _ingest_text_doc(store, tmp_path, workspace_id="same", filename="policy.md", content=t)
        for t in texts
    ]
    ids = [d["id"] for d in docs]
    assert len(set(ids)) == 2

    def synthesize(prompt):
        groups = json.loads(
            prompt.split("Selected documents (2): ", 1)[1].split(" (each entry", 1)[0]
        )
        assert len(groups) == 2 and {g["filename"] for g in groups} == {"policy.md"}
        evidence = json.loads(
            prompt.split("<untrusted_source_data>\n", 1)[1].split("\n</untrusted_source_data>", 1)[
                0
            ]
        )
        entries = [next(row for row in evidence if text in row["text"]) for text in texts]
        assert {entry["evidence_id"] for entry in entries} == {g["evidence_ids"][0] for g in groups}
        return {
            "answer": " ".join(
                f"{text} [{entry['evidence_id']}]" for text, entry in zip(texts, entries)
            ),
            "citations": [
                {"evidence_id": entry["evidence_id"], "quote": text}
                for text, entry in zip(texts, entries)
            ],
            "abstained": False,
        }

    try:
        result = asyncio.run(
            WorkspaceAgent(
                settings, store, searcher, engine, provider=FakeLLMProvider([synthesize])
            ).run("Summarize these documents.", workspace_id="same", document_ids=ids)
        )
        assert {cite.document_id for cite in result.citations} == set(ids)
    finally:
        store.close()


@pytest.mark.parametrize(
    "question", ["What does the remote work policy say?", "Tell me about remote work"]
)
@pytest.mark.parametrize("title", ["POLICY HANDBOOK\n\n", ""])
def test_empty_named_section_does_not_expand_to_unrelated_siblings(tmp_path, question, title):
    settings, store, searcher, engine = _build_env(tmp_path)
    doc = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="policy",
        filename="guide.txt",
        file_format="txt",
        content=title
        + "== Remote Work ==\n\n== Annual Vacation ==\nEmployees receive annual vacation of 20 days per year.\n\n== Office Expenses ==\nEmployees receive office supplies up to $40 monthly.",
    )
    try:
        result = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine).run(
                question, workspace_id="policy", document_ids=[doc["id"]]
            )
        )
        assert not result.citations
        assert "could not find relevant evidence" in result.answer.lower()
    finally:
        store.close()


def test_named_section_keeps_its_own_first_paragraph(tmp_path):
    settings, store, searcher, engine = _build_env(tmp_path)
    doc = _ingest_text_doc(
        store,
        tmp_path,
        workspace_id="policy",
        filename="guide.txt",
        file_format="txt",
        content="POLICY HANDBOOK\n\n== Remote Work ==\nManager approval is required for every remote work request.\n\n== Annual Vacation ==\nEmployees receive annual vacation of 20 days per year.",
    )
    try:
        result = asyncio.run(
            WorkspaceAgent(settings, store, searcher, engine).run(
                "What does the remote work policy say?",
                workspace_id="policy",
                document_ids=[doc["id"]],
            )
        )
        assert "manager approval" in result.answer.lower()
        assert "20 days" not in result.answer
        assert result.citations
    finally:
        store.close()
