"""Tests for persistent conversations, workspace/sandbox isolation, and server-side history hydration."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from test_hosted_sandbox import CitationModel
from test_hosted_sandbox import config as sandbox_config

from agentic_rag.api import create_app
from agentic_rag.config import Settings
from agentic_rag.providers import FallbackProvider
from agentic_rag.workspace_store import ConversationScopeError, WorkspaceStore
from scripts.evaluate_multi_domain import _parse_sse_events, _upload_and_wait

ROOT = Path(__file__).resolve().parents[1]


def _make_local_settings(tmp_path: Path, *, allow_extractive: bool = False) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="none",
        retrieval_mode="demo",
        storage_dir=tmp_path / "storage",
        demo_data_dir=ROOT / "data/public",
        sample_data_dir=ROOT / "data/sample/harbordesk",
        uploads_enabled=True,
        sandbox_mode=False,
        allow_extractive_fallback=allow_extractive,
    )


def _seed_travel_files(root: Path) -> Path:
    files = root / "travel_files"
    files.mkdir(parents=True, exist_ok=True)
    (files / "travel-policy.md").write_text(
        "# Business Travel Policy\n\n"
        "## Hotel Lodging\n"
        "The hotel reimbursement limit is $220 per night for domestic business travel. "
        "Hotel lodging reimbursement does not include local taxes; local taxes are reimbursed separately with itemized receipts.\n\n"
        "## Meals\n"
        "Hotel reimbursement does not cover meals; meals are reimbursed separately up to $65 per day.\n",
        encoding="utf-8",
    )
    (files / "equipment-policy.md").write_text(
        "# Equipment Policy\n\nRemote employees receive a $500 home office equipment stipend.\n",
        encoding="utf-8",
    )
    return files


def _post_chat(client: TestClient, payload: dict) -> tuple[int, list[tuple[str, dict]]]:
    response = client.post("/api/chat", json=payload)
    if response.status_code != 200:
        return response.status_code, []
    return response.status_code, _parse_sse_events(response.text)


def test_conversation_crud_recency_and_cascade_delete(tmp_path: Path) -> None:
    cfg = _make_local_settings(tmp_path)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        ws = client.post("/api/workspaces", json={"name": "Alpha"}).json()["workspace"]["id"]

        # Store caps overly long titles cleanly
        store: WorkspaceStore = client.app.state.workspace_store
        capped = store.create_conversation(
            ws,
            title="   Capped   Title   " + ("x" * 150),
            conversation_id="conv-capped-0",
        )
        assert len(capped["title"]) == 120
        assert capped["title"].startswith("Capped Title ")
        assert store.delete_conversation(ws, "conv-capped-0") is True

        # Create two conversations via API
        c1_res = client.post(
            f"/api/workspaces/{ws}/conversations",
            json={
                "title": "   First   Chat   ",
                "conversation_id": "conv-first-1",
                "selected_document_ids": ["doc-a", "doc-a", "doc-b"],
            },
        )
        assert c1_res.status_code == 201
        c1 = c1_res.json()["conversation"]
        assert c1["id"] == "conv-first-1"
        assert c1["title"] == "First Chat"
        assert c1["selected_document_ids"] == ["doc-a", "doc-b"]
        assert c1["message_count"] == 0

        c2_res = client.post(
            f"/api/workspaces/{ws}/conversations",
            json={"title": "Second Chat", "conversation_id": "conv-second-2"},
        )
        assert c2_res.status_code == 201

        # Most recently updated appears first
        listed = client.get(f"/api/workspaces/{ws}/conversations")
        assert listed.status_code == 200
        assert [c["id"] for c in listed.json()["conversations"]] == [
            "conv-second-2",
            "conv-first-1",
        ]

        # Rename & update selected_document_ids on c1 -> c1 becomes most recent
        patched = client.patch(
            f"/api/workspaces/{ws}/conversations/conv-first-1",
            json={"title": "Renamed First", "selected_document_ids": ["doc-c"]},
        )
        assert patched.status_code == 200
        updated = patched.json()["conversation"]
        assert updated["title"] == "Renamed First"
        assert updated["selected_document_ids"] == ["doc-c"]

        listed_after_patch = client.get(f"/api/workspaces/{ws}/conversations").json()[
            "conversations"
        ]
        assert [c["id"] for c in listed_after_patch] == ["conv-first-1", "conv-second-2"]

        # Get conversation with messages
        got = client.get(f"/api/workspaces/{ws}/conversations/conv-first-1")
        assert got.status_code == 200
        assert got.json()["conversation"]["id"] == "conv-first-1"
        assert got.json()["messages"] == []

        # Delete conversation
        deleted = client.delete(f"/api/workspaces/{ws}/conversations/conv-second-2")
        assert deleted.status_code == 200
        assert deleted.json() == {"deleted": True, "id": "conv-second-2"}
        assert client.get(f"/api/workspaces/{ws}/conversations/conv-second-2").status_code == 404
        assert client.delete(f"/api/workspaces/{ws}/conversations/conv-second-2").status_code == 404


def test_workspace_cascade_and_sandbox_wipe_delete_conversations(tmp_path: Path) -> None:
    store = WorkspaceStore(tmp_path / "ws.db")
    try:
        store.ensure_workspace("ws-one")
        store.create_conversation("ws-one", title="Keep", conversation_id="conv-ws-1")
        store.append_conversation_turn(
            "ws-one",
            "conv-ws-1",
            question="Q1?",
            answer_event={"answer": "A1.", "citations": [], "tools": []},
            document_ids=["doc-1"],
        )
        assert store.get_conversation("ws-one", "conv-ws-1") is not None

        with store._connect() as conn:
            conn.execute("DELETE FROM workspaces WHERE id = ?", ("ws-one",))
            remaining_msgs = conn.execute(
                "SELECT COUNT(*) AS cnt FROM conversation_messages WHERE conversation_id = ?",
                ("conv-ws-1",),
            ).fetchone()["cnt"]
        assert remaining_msgs == 0
        assert store.list_conversations("ws-one") == []
    finally:
        store.close()

    # SandboxManager.wipe_session also clears conversations cleanly
    cfg = Settings(
        _env_file=None,
        storage_dir=tmp_path / "sb",
        uploads_enabled=False,
        sandbox_mode=True,
        sandbox_secret="test-sandbox-secret",
    )
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        ws = next(
            w["id"]
            for w in client.get("/api/workspaces").json()["workspaces"]
            if w.get("is_sandbox")
        )
        created = client.post(
            f"/api/workspaces/{ws}/conversations",
            json={"title": "Sandbox Thread", "conversation_id": "conv-sb-1"},
        )
        assert created.status_code == 201
        assert len(client.get(f"/api/workspaces/{ws}/conversations").json()["conversations"]) == 1

        reset = client.post("/api/sandbox/reset")
        assert reset.status_code == 200
        assert client.get(f"/api/workspaces/{ws}/conversations").json()["conversations"] == []
        assert client.get(f"/api/workspaces/{ws}/conversations/conv-sb-1").status_code == 404


def test_cross_workspace_conversation_isolation(tmp_path: Path) -> None:
    files = _seed_travel_files(tmp_path)
    cfg = _make_local_settings(tmp_path)
    with TestClient(create_app(settings=cfg, provider=None)) as client:
        ws_a = client.post("/api/workspaces", json={"name": "Workspace A"}).json()["workspace"][
            "id"
        ]
        ws_b = client.post("/api/workspaces", json={"name": "Workspace B"}).json()["workspace"][
            "id"
        ]
        _upload_and_wait(client, ws_b, files)

        res = client.post(
            f"/api/workspaces/{ws_a}/conversations",
            json={"title": "Secret A", "conversation_id": "shared-conv-id"},
        )
        assert res.status_code == 201

        # Workspace B gets 404 for GET / PATCH / DELETE / POST create / POST chat
        assert client.get(f"/api/workspaces/{ws_b}/conversations/shared-conv-id").status_code == 404
        assert (
            client.patch(
                f"/api/workspaces/{ws_b}/conversations/shared-conv-id",
                json={"title": "Hijacked"},
            ).status_code
            == 404
        )
        assert (
            client.delete(f"/api/workspaces/{ws_b}/conversations/shared-conv-id").status_code == 404
        )
        assert (
            client.post(
                f"/api/workspaces/{ws_b}/conversations",
                json={"title": "Overwrite", "conversation_id": "shared-conv-id"},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/chat",
                json={
                    "workspace_id": ws_b,
                    "conversation_id": "shared-conv-id",
                    "question": "What is the hotel reimbursement limit?",
                },
            ).status_code
            == 404
        )

        # Workspace A's conversation remains intact
        got_a = client.get(f"/api/workspaces/{ws_a}/conversations/shared-conv-id")
        assert got_a.status_code == 200
        assert got_a.json()["conversation"]["title"] == "Secret A"


def test_store_rejects_cross_workspace_append_with_scope_error(tmp_path: Path) -> None:
    store = WorkspaceStore(tmp_path / "scope.db")
    try:
        store.create_conversation("ws-a", title="A", conversation_id="conv-locked")
        with pytest.raises(ConversationScopeError):
            store.create_conversation("ws-b", title="B", conversation_id="conv-locked")
        with pytest.raises(ConversationScopeError):
            store.append_conversation_turn(
                "ws-b",
                "conv-locked",
                question="Hijack?",
                answer_event={"answer": "No.", "citations": [], "tools": []},
            )
    finally:
        store.close()


def test_sandbox_and_readonly_sample_isolation(tmp_path: Path, shared_objects) -> None:
    with (
        TestClient(
            create_app(
                settings=sandbox_config(tmp_path / "visitor-a"),
                sandbox_objects=shared_objects,
                provider=CitationModel(),
            )
        ) as visitor_a,
        TestClient(
            create_app(
                settings=sandbox_config(tmp_path / "visitor-b"),
                sandbox_objects=shared_objects,
                provider=CitationModel(),
            )
        ) as visitor_b,
    ):
        ws_a = next(
            w["id"]
            for w in visitor_a.get("/api/workspaces").json()["workspaces"]
            if w.get("is_sandbox")
        )
        ws_b = next(
            w["id"]
            for w in visitor_b.get("/api/workspaces").json()["workspaces"]
            if w.get("is_sandbox")
        )
        assert ws_a != ws_b

        # Read-only sample rejects server-side conversation mutations with 403 and returns empty list
        assert visitor_a.get("/api/workspaces/sample/conversations").json() == {"conversations": []}
        assert visitor_a.get("/api/workspaces/sample/conversations/any").status_code == 404
        assert (
            visitor_a.post(
                "/api/workspaces/sample/conversations", json={"title": "Demo"}
            ).status_code
            == 403
        )
        assert (
            visitor_a.patch(
                "/api/workspaces/sample/conversations/any", json={"title": "Demo"}
            ).status_code
            == 403
        )
        assert visitor_a.delete("/api/workspaces/sample/conversations/any").status_code == 403

        # Visitor A creates and chats into their sandbox conversation
        created = visitor_a.post(
            f"/api/workspaces/{ws_a}/conversations",
            json={"title": "Beacon Notes", "conversation_id": "conv-sb-beacon"},
        )
        assert created.status_code == 201

        from test_hosted_sandbox import fictional_pdf

        up = visitor_a.post(
            f"/api/workspaces/{ws_a}/documents",
            files={"file": ("beacon.pdf", fictional_pdf(), "application/pdf")},
        )
        assert up.status_code == 202
        doc_id = up.json()["document"]["id"]

        status, evs = _post_chat(
            visitor_a,
            {
                "workspace_id": ws_a,
                "document_ids": [doc_id],
                "conversation_id": "conv-sb-beacon",
                "question": "What was Project Beacon's lodging expense?",
            },
        )
        assert status == 200
        ans = next(d for t, d in evs if t == "answer")
        assert ans["conversation_id"] == "conv-sb-beacon"

        # Another worker with Visitor A's cookie sees the persisted conversation and message
        with TestClient(
            create_app(
                settings=sandbox_config(tmp_path / "visitor-a-worker2"),
                sandbox_objects=shared_objects,
                provider=CitationModel(),
            )
        ) as worker2:
            worker2.cookies.update(visitor_a.cookies)
            loaded = worker2.get(f"/api/workspaces/{ws_a}/conversations/conv-sb-beacon")
            assert loaded.status_code == 200
            assert loaded.json()["conversation"]["selected_document_ids"] == [doc_id]
            assert len(loaded.json()["messages"]) == 1
            assert "850 credits" in loaded.json()["messages"][0]["answer"]

        # Visitor B cannot access or mutate Visitor A's sandbox conversation
        assert visitor_b.get(f"/api/workspaces/{ws_a}/conversations").status_code == 404
        assert (
            visitor_b.get(f"/api/workspaces/{ws_a}/conversations/conv-sb-beacon").status_code == 404
        )
        assert (
            visitor_b.patch(
                f"/api/workspaces/{ws_a}/conversations/conv-sb-beacon",
                json={"title": "Steal"},
            ).status_code
            == 404
        )
        assert (
            visitor_b.delete(f"/api/workspaces/{ws_a}/conversations/conv-sb-beacon").status_code
            == 404
        )
        assert (
            visitor_b.post(
                "/api/chat",
                json={
                    "workspace_id": ws_a,
                    "conversation_id": "conv-sb-beacon",
                    "question": "Steal?",
                },
            ).status_code
            == 404
        )

        # Reset wipes sandbox conversations cleanly
        assert visitor_a.post("/api/sandbox/reset").status_code == 200
        assert visitor_a.get(f"/api/workspaces/{ws_a}/conversations").json() == {
            "conversations": []
        }


def test_chat_persists_turns_and_hydrates_scoped_history_server_side(
    tmp_path: Path, monkeypatch
) -> None:
    files = _seed_travel_files(tmp_path)

    class ProbeProvider:
        name = "gemini"
        model = "probe-model"

        def __init__(self) -> None:
            self.synth_prompts: list[str] = []

        async def generate_json(self, *, system_prompt: str, user_prompt: str, **kwargs):
            if "bounded planner" in system_prompt:
                return {"action": "answer", "reason": "Enough evidence"}
            self.synth_prompts.append(user_prompt)
            evidence = json.loads(
                user_prompt.split("<untrusted_source_data>\n", 1)[1].split(
                    "\n</untrusted_source_data>", 1
                )[0]
            )
            hit = next(
                (row for row in evidence if "local taxes" in row["text"].lower()),
                next(
                    (row for row in evidence if "220" in row["text"]),
                    evidence[0],
                ),
            )
            quote = hit["text"].splitlines()[0].strip()
            for line in hit["text"].splitlines():
                if "local taxes" in line.lower() or "220" in line or "500" in line:
                    quote = line.strip()
                    break
            return {
                "answer": f"Verified answer from source [{hit['evidence_id']}].",
                "citations": [{"evidence_id": hit["evidence_id"], "quote": quote}],
                "abstained": False,
            }

        async def aclose(self) -> None:
            pass

    probe = ProbeProvider()
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.setattr("agentic_rag.api.build_provider", lambda _: FallbackProvider([probe]))
    cfg = _make_local_settings(tmp_path)

    with TestClient(create_app(settings=cfg)) as client:
        ws = client.post("/api/workspaces", json={"name": "Hydration"}).json()["workspace"]["id"]
        ids = _upload_and_wait(client, ws, files)
        travel_id = ids["travel-policy.md"]
        equip_id = ids["equipment-policy.md"]

        # Turn 1 on [travel_id] (auto-creates conversation)
        status, evs = _post_chat(
            client,
            {
                "workspace_id": ws,
                "document_ids": [travel_id],
                "conversation_id": "conv-hydrate-1",
                "question": "What is the hotel reimbursement limit?",
            },
        )
        assert status == 200
        ans1 = next(d for t, d in evs if t == "answer")
        assert ans1["conversation_id"] == "conv-hydrate-1"

        # Turn 2 on different scope [equip_id] in the same conversation
        status, _ = _post_chat(
            client,
            {
                "workspace_id": ws,
                "document_ids": [equip_id],
                "conversation_id": "conv-hydrate-1",
                "question": "What is the equipment stipend?",
            },
        )
        assert status == 200

        # Manually seed an extractive turn on [travel_id] to verify extractive answer omission
        store: WorkspaceStore = client.app.state.workspace_store
        store.append_conversation_turn(
            ws,
            "conv-hydrate-1",
            question="Does it cover meals?",
            answer_event={
                "answer": "EXTRACTIVE_UNTRUSTED_TEXT",
                "answer_mode": "extractive",
                "answer_provider": "extractive",
                "answer_model": None,
                "citations": [{"id": "1", "kind": "document", "title": "x", "excerpt": "y"}],
                "tools": [],
            },
            document_ids=[travel_id],
        )

        # Turn 3 on [travel_id] WITHOUT client history -> hydrates matching-scope turns only
        status, _ = _post_chat(
            client,
            {
                "workspace_id": ws,
                "document_ids": [travel_id],
                "conversation_id": "conv-hydrate-1",
                "question": "Does that include local taxes?",
            },
        )
        assert status == 200

        last_prompt = probe.synth_prompts[-1]
        assert "<untrusted_conversation_history>" in last_prompt
        history_json = last_prompt.split("<untrusted_conversation_history>\n", 1)[1].split(
            "\n</untrusted_conversation_history>", 1
        )[0]
        history_entries = json.loads(history_json)
        assert [e["question"] for e in history_entries] == [
            "What is the hotel reimbursement limit?",
            "Does it cover meals?",
        ]
        # Verified LLM turn retains answer; extractive turn omits answer; other scope is excluded
        assert "answer" in history_entries[0]
        assert "answer" not in history_entries[1]
        assert "equipment stipend" not in history_json.lower()
        assert "EXTRACTIVE_UNTRUSTED_TEXT" not in history_json

        # Verify conversation endpoint reflects all persisted turns and latest scope
        loaded = client.get(f"/api/workspaces/{ws}/conversations/conv-hydrate-1")
        assert loaded.status_code == 200
        payload = loaded.json()
        assert payload["conversation"]["message_count"] == 4
        assert payload["conversation"]["selected_document_ids"] == [travel_id]
        assert [m["question"] for m in payload["messages"]] == [
            "What is the hotel reimbursement limit?",
            "What is the equipment stipend?",
            "Does it cover meals?",
            "Does that include local taxes?",
        ]


@pytest.mark.parametrize("initial_exists", [True, False])
@pytest.mark.parametrize("recreate", [True, False])
def test_deleted_conversation_does_not_receive_inflight_answer(
    tmp_path: Path, initial_exists: bool, recreate: bool
) -> None:
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from agentic_rag.models import AnswerEvent

    started = threading.Event()
    release = threading.Event()

    class PausedAgent:
        async def run(self, *args, **kwargs):
            started.set()
            assert await asyncio.to_thread(release.wait, 5)
            return AnswerEvent(answer="Completed old turn")

    cfg = _make_local_settings(tmp_path)
    app = create_app(settings=cfg, provider=None, workspace_agent=PausedAgent())
    with TestClient(app) as client, ThreadPoolExecutor(max_workers=1) as pool:
        ws = client.post("/api/workspaces", json={"name": "Race"}).json()["workspace"]["id"]
        cid = "conv-paused"
        url = f"/api/workspaces/{ws}/conversations/{cid}"
        create_url = f"/api/workspaces/{ws}/conversations"
        if initial_exists:
            assert client.post(create_url, json={"conversation_id": cid}).status_code == 201

        future = pool.submit(
            _post_chat,
            client,
            {"workspace_id": ws, "conversation_id": cid, "question": "What is a fixture?"},
        )
        try:
            assert started.wait(timeout=5)
            # A first-turn reservation is not a visible empty conversation.
            if not initial_exists:
                assert client.get(url).status_code == 404
            assert client.delete(url).status_code == 200
            assert client.get(url).status_code == 404
            if recreate:
                assert (
                    client.post(
                        create_url, json={"conversation_id": cid, "title": "Replacement"}
                    ).status_code
                    == 201
                )
        finally:
            release.set()

        status, events = future.result(timeout=5)
        assert status == 200
        assert any(
            kind == "error" and msg["message"] == "Conversation not found." for kind, msg in events
        )
        assert not any(kind == "answer" for kind, _ in events)
        response = client.get(url)
        if recreate:
            assert response.status_code == 200
            assert response.json()["messages"] == []
            assert response.json()["conversation"]["title"] == "Replacement"
        else:
            assert response.status_code == 404


@pytest.mark.parametrize("timeout", [False, True])
def test_failed_first_turn_does_not_leave_conversation_or_reservation(
    tmp_path: Path, timeout: bool
) -> None:
    import asyncio

    from agentic_rag.workspace_agent import WorkspaceInputError

    class FailingAgent:
        async def run(self, *args, **kwargs):
            if timeout:
                await asyncio.sleep(5)
            raise WorkspaceInputError("Fictional input rejected")

    cfg = _make_local_settings(tmp_path).model_copy(
        update={"chat_timeout_seconds": 0.05 if timeout else 5}
    )
    with TestClient(
        create_app(settings=cfg, provider=None, workspace_agent=FailingAgent())
    ) as client:
        ws = client.post("/api/workspaces", json={"name": "Failure"}).json()["workspace"]["id"]
        status, events = _post_chat(
            client, {"workspace_id": ws, "conversation_id": "conv-failed", "question": "Test?"}
        )
        assert status == 200
        assert any(kind == "error" for kind, _ in events)
        assert client.get(f"/api/workspaces/{ws}/conversations/conv-failed").status_code == 404
        store: WorkspaceStore = client.app.state.workspace_store
        with store._connect() as conn:
            assert (
                conn.execute("SELECT COUNT(*) FROM conversation_turn_reservations").fetchone()[0]
                == 0
            )


def test_hosted_conversation_delete_wins_snapshot_conflict(tmp_path: Path, shared_objects) -> None:
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from agentic_rag.models import AnswerEvent

    started = threading.Event()
    release = threading.Event()

    class PausedAgent:
        async def run(self, *args, **kwargs):
            started.set()
            assert await asyncio.to_thread(release.wait, 5)
            return AnswerEvent(answer="Old hosted answer")

    with (
        TestClient(
            create_app(
                settings=sandbox_config(tmp_path / "chat"),
                sandbox_objects=shared_objects,
                provider=None,
                workspace_agent=PausedAgent(),
            )
        ) as chat_client,
        TestClient(
            create_app(
                settings=sandbox_config(tmp_path / "delete"),
                sandbox_objects=shared_objects,
                provider=None,
            )
        ) as delete_client,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        ws = next(
            w["id"]
            for w in chat_client.get("/api/workspaces").json()["workspaces"]
            if w.get("is_sandbox")
        )
        cid = "conv-hosted-race"
        url = f"/api/workspaces/{ws}/conversations/{cid}"
        assert (
            chat_client.post(
                f"/api/workspaces/{ws}/conversations", json={"conversation_id": cid}
            ).status_code
            == 201
        )
        delete_client.cookies.update(chat_client.cookies)
        future = pool.submit(
            _post_chat,
            chat_client,
            {"workspace_id": ws, "conversation_id": cid, "question": "Test?"},
        )
        try:
            assert started.wait(timeout=5)
            assert delete_client.delete(url).status_code == 200
        finally:
            release.set()
        status, events = future.result(timeout=5)
        assert status == 200
        assert any(
            kind == "error" and "changed in another request" in msg["message"]
            for kind, msg in events
        )
        assert not any(kind == "answer" for kind, _ in events)
        assert chat_client.get(url).status_code == 404
