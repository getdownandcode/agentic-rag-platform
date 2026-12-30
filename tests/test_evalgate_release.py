from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

from agentic_rag.api import deployment_revision

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


release_module = load_script("release")
regression = load_script("check_evalgate_regression")
SHA = "a" * 40
ID = "dpl_abc123"


def production():
    return {
        "id": ID,
        "name": release_module.PROJECT,
        "readyState": "READY",
        "target": "production",
        "meta": {"ragRevision": SHA},
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("readyState", "ERROR"),
        ("target", "preview"),
        ("name", "other-project"),
        ("id", "invalid"),
        ("meta", {"ragRevision": "b" * 40}),
    ],
)
def test_release_refuses_wrong_deployment(field, value):
    deployment = production()
    deployment[field] = value
    with pytest.raises(ValueError):
        release_module.verify_release(deployment, production(), SHA)


def test_alias_must_resolve_to_exact_deployment_and_payload():
    assert release_module.verify_release(production(), production(), SHA) == ID
    alias = production()
    alias["id"] = "dpl_other"
    with pytest.raises(ValueError):
        release_module.verify_release(production(), alias, SHA)
    payload = release_module.dispatch_payload(SHA, ID)
    assert payload["event_type"] == "target-deployed"
    assert payload["client_payload"]["rag_revision"] == SHA
    assert payload["client_payload"]["target_url"] == release_module.TARGET
    assert SHA in payload["client_payload"]["label"]


@pytest.mark.parametrize(
    "name",
    [
        ".env",
        ".env.local",
        "frontend/.env.production",
        "data/storage/user.pdf",
        ".vercel/project.json",
    ],
)
def test_archive_excludes_private_material(name):
    with pytest.raises(ValueError):
        release_module.validate_archive(["README.md", name])


def test_archive_and_cli_deployment_url():
    release_module.validate_archive([".env.example", "src/main.py", "data/evaluation/demo.pdf"])
    host = "project-deployment.vercel.app"
    for output in (
        json.dumps({"deployment": {"url": host}}),
        f"https://{host}",
        json.dumps({"url": f"https://{host}"}),
    ):
        assert release_module.deployment_url(output) == f"https://{host}"
    with pytest.raises(ValueError):
        release_module.deployment_url("https://not-vercel.example")


def test_deployment_revision_is_exact_nonsecret_sha(monkeypatch):
    monkeypatch.setenv("VERCEL_GIT_COMMIT_SHA", "")
    monkeypatch.setenv("RAG_RELEASE_REVISION", SHA)
    assert deployment_revision() == SHA
    monkeypatch.setenv("VERCEL_GIT_COMMIT_SHA", "b" * 40)
    assert deployment_revision() == "b" * 40
    monkeypatch.setenv("VERCEL_GIT_COMMIT_SHA", "not-a-sha")
    assert deployment_revision() is None


def fixture_report():
    return {
        "adapter": "offline_rag",
        "dataset_name": "golden_harbordesk_15.jsonl",
        "judge_enabled": False,
        "cases": [
            {"case_id": f"q{i}", "question": f"Question {i}?", "passed": i != 1, "error": None}
            for i in range(15)
        ],
    }


def test_offline_regression_does_not_reclassify_known_failure():
    baseline = fixture_report()
    assert regression.compare(baseline, deepcopy(baseline)) == ({"q1"}, set())
    actual = deepcopy(baseline)
    actual["cases"][3]["passed"] = False
    assert regression.compare(baseline, actual) == ({"q1", "q3"}, {"q3"})
    actual = deepcopy(baseline)
    actual["cases"][1]["error"] = "connection lost"
    assert regression.compare(baseline, actual) == ({"q1"}, {"q1"})
    actual = deepcopy(baseline)
    actual["cases"][1]["passed"] = True
    assert regression.compare(baseline, actual) == (set(), set())
    actual["adapter"] = "mock_good"
    with pytest.raises(ValueError):
        regression.compare(baseline, actual)


def test_release_dispatches_once_and_rejects_stale_alias(monkeypatch):
    monkeypatch.setattr(release_module, "clean_pushed_revision", lambda: SHA)
    monkeypatch.setattr(release_module, "verify_runtime_revision", lambda revision: None)
    sent = []

    def fake_vc(*args, **kw):
        return json.dumps(production())

    def fake_command(*args, **kw):
        if args[:3] == ("gh", "api", "--method"):
            sent.append(json.loads(kw["stdin"]))
        return ""

    monkeypatch.setattr(release_module, "vc", fake_vc)
    monkeypatch.setattr(release_module, "command", fake_command)
    assert release_module.release(existing_id=ID) == ID
    assert len(sent) == 1

    def stale(*args, **kw):
        result = production()
        if args[0] == "inspect" and args[1] == release_module.TARGET:
            result["id"] = "dpl_old"
        return json.dumps(result)

    monkeypatch.setattr(release_module, "vc", stale)
    with pytest.raises(ValueError):
        release_module.release(existing_id=ID)
    assert len(sent) == 1


def test_release_helper_defers_to_exact_production_status_authority(monkeypatch):
    monkeypatch.setattr(release_module, "clean_pushed_revision", lambda: SHA)
    monkeypatch.setattr(release_module, "verify_runtime_revision", lambda revision: None)
    monkeypatch.setattr(release_module, "vc", lambda *args, **kw: json.dumps(production()))
    commands = []

    def fake_command(*args, **kw):
        commands.append(args)
        if "evalgate-production.yml/runs" in " ".join(args):
            assert f"head_sha={SHA}" in " ".join(args)
            return "12345"
        return ""

    monkeypatch.setattr(release_module, "command", fake_command)
    assert release_module.release(existing_id=ID) == ID
    assert all("--method" not in args for args in commands)
