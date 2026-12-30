"""Run the real workflow shell against public metadata doubles (no inference)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = (ROOT / ".github/workflows/evalgate-production.yml").read_text()
SHA = "a" * 40
TITLE = f"RAG {SHA} · production smoke"


def shell(name: str) -> str:
    block = WORKFLOW.split(f"      - name: {name}\n", 1)[1].split("\n      - ", 1)[0]
    return textwrap.dedent(block.split("        run: |\n", 1)[1])


@pytest.fixture
def doubles(tmp_path):
    for name, script in {
        "gh": """
import os,sys
if '/jobs?' in ' '.join(sys.argv):
    print(os.environ['PREVIOUS_JOBS'])
elif '--method POST' in ' '.join(sys.argv):
    open(os.environ['CALLED'], 'w').write('POST')
else:
    print(os.environ.get('PREVIOUS_RUNS',''))
""",
        "curl": """
import os,sys
args=' '.join(sys.argv)
if os.environ.get('CURL_FAIL')=='yes':
    sys.exit(22)
if 'raw.githubusercontent.com' in args:
    print(os.environ['PUBLIC_INDEX'])
elif 'event=workflow_dispatch' in args:
    print(os.environ['REMOTE_RUNS'])
elif 'event=repository_dispatch' in args:
    print(os.environ['REPO_RUNS'])
else:
    print(os.environ['RUNTIME'])
""",
        "uv": """
import json,os,sys
open(os.environ['CALLED'], 'w').write(json.dumps(sys.argv[1:]))
""",
        "sleep": "pass",
    }.items():
        command = tmp_path / name
        command.write_text(f"#!{sys.executable}\n{textwrap.dedent(script)}\n")
        command.chmod(0o755)
    env = dict(
        os.environ,
        PATH=str(tmp_path) + os.pathsep + os.environ["PATH"],
        REVISION=SHA,
        STATUS_URL="https://vercel.com/getdownandcodes-projects/agentic-rag-platform/aBc123",
        GITHUB_OUTPUT=str(tmp_path / "output"),
        GITHUB_RUN_ID="20",
        GITHUB_RUN_ATTEMPT="1",
        GH_TOKEN="",
        PREVIOUS_RUNS="",
        PREVIOUS_JOBS='{"jobs":[]}',
        PUBLIC_INDEX="[]",
        REMOTE_RUNS='{"workflow_runs":[]}',
        REPO_RUNS='{"workflow_runs":[]}',
        RUNTIME=json.dumps({"deployment_revision": SHA}),
        CALLED=str(tmp_path / "called"),
    )
    return env


def run_step(doubles, step, **overrides):
    result = subprocess.run(
        ["bash", "-c", shell(step)],
        env=dict(doubles, **overrides),
        cwd=Path(doubles["GITHUB_OUTPUT"]).parent,
        capture_output=True,
        text=True,
        check=False,
    )
    return result


def output(doubles):
    path = Path(doubles["GITHUB_OUTPUT"])
    return path.read_text() if path.exists() else ""


def test_release_gate_exact_commit_and_verified_production(doubles):
    result = run_step(
        doubles, "Verify current main and live production revision", PREVIOUS_RUNS=SHA
    )
    assert result.returncode == 0, result.stderr
    assert "confirmed=true" in output(doubles)


def test_release_gate_refuses_stale_main(doubles):
    result = run_step(
        doubles, "Verify current main and live production revision", PREVIOUS_RUNS="b" * 40
    )
    assert result.returncode == 0
    assert "confirmed=true" not in output(doubles)


def test_no_cross_repository_token_chooses_only_local_route(doubles):
    result = run_step(doubles, "Choose evaluation route and dispatch if configured")
    assert result.returncode == 0 and "route=local" in output(doubles)
    assert not Path(doubles["CALLED"]).exists()


def test_configured_cross_repository_route_does_not_select_local(doubles):
    result = run_step(
        doubles,
        "Choose evaluation route and dispatch if configured",
        GH_TOKEN="fictional-token",
    )
    assert result.returncode == 0
    assert "route=remote" in output(doubles)
    assert "route=local" not in output(doubles)
    assert Path(doubles["CALLED"]).read_text() == "POST"


@pytest.mark.parametrize("verdict", ["success", "failure", "cancelled"])
def test_previous_attempt_in_any_run_attempt_suppresses_duplicate(doubles, verdict):
    jobs = {
        "jobs": [
            {
                "steps": [
                    {
                        "name": "Run bounded canonical smoke locally",
                        "status": "completed",
                        "conclusion": verdict,
                    }
                ]
            },
            {
                "steps": [
                    {
                        "name": "Run bounded canonical smoke locally",
                        "status": "completed",
                        "conclusion": "skipped",
                    }
                ]
            },
        ]
    }
    result = run_step(
        doubles,
        "Check previous same-repository smoke attempts",
        PREVIOUS_RUNS="10",
        PREVIOUS_JOBS=json.dumps(jobs),
    )
    assert result.returncode == 0, result.stderr
    assert "eligible=true" not in output(doubles)
    assert "filter=all" in shell("Check previous same-repository smoke attempts")


def test_only_skipped_prior_status_is_not_an_attempt(doubles):
    jobs = {
        "jobs": [
            {
                "steps": [
                    {
                        "name": "Run bounded canonical smoke locally",
                        "status": "completed",
                        "conclusion": "skipped",
                    }
                ]
            }
        ]
    }
    result = run_step(
        doubles,
        "Check previous same-repository smoke attempts",
        PREVIOUS_RUNS="10",
        PREVIOUS_JOBS=json.dumps(jobs),
    )
    assert result.returncode == 0
    assert "eligible=true" in output(doubles)


def test_retry_same_workflow_id_cannot_repeat_inference(doubles):
    result = run_step(
        doubles, "Check previous same-repository smoke attempts", GITHUB_RUN_ATTEMPT="2"
    )
    assert result.returncode == 0 and "eligible=true" not in output(doubles)


@pytest.mark.parametrize("suite", ["smoke", "full15", "full30"])
def test_existing_exact_evalgate_workflow_suppresses_local_smoke(doubles, suite):
    history = {
        "workflow_runs": [
            {
                "path": ".github/workflows/eval-gate.yml",
                "head_branch": "main",
                "display_title": f"RAG {SHA} · production {suite}",
            }
        ]
    }
    result = run_step(
        doubles, "Run bounded canonical smoke locally", REMOTE_RUNS=json.dumps(history)
    )
    assert result.returncode == 0, result.stderr
    assert not Path(doubles["CALLED"]).exists()


@pytest.mark.parametrize("passed", [True, False])
def test_existing_public_live_attempt_counts_even_if_blocked(doubles, passed):
    index = [
        {
            "adapter": "live_http",
            "target_revision": SHA,
            "workspace_live_contract": True,
            "passed_gate": passed,
        }
    ]
    result = run_step(
        doubles, "Run bounded canonical smoke locally", PUBLIC_INDEX=json.dumps(index)
    )
    assert result.returncode == 0
    assert not Path(doubles["CALLED"]).exists()


def test_offline_report_does_not_masquerade_as_a_live_attempt(doubles):
    index = [{"adapter": "offline_rag", "target_revision": SHA, "workspace_live_contract": False}]
    result = run_step(
        doubles, "Run bounded canonical smoke locally", PUBLIC_INDEX=json.dumps(index)
    )
    assert result.returncode == 0, result.stderr
    args = json.loads(Path(doubles["CALLED"]).read_text())
    assert args[args.index("--target-revision") + 1] == SHA
    assert args[args.index("--dataset") + 1] == "datasets/workspace_harbordesk_smoke.jsonl"
    assert args[args.index("--judge-provider") + 1] == "none"
    assert "--workspace-live" in args and "--public-artifact" in args
    assert "--observe-public-sample" not in args
    assert "attempted=true" in output(doubles)


def test_unavailable_public_metadata_fails_closed(doubles):
    result = run_step(doubles, "Run bounded canonical smoke locally", CURL_FAIL="yes")
    assert result.returncode != 0
    assert not Path(doubles["CALLED"]).exists()


def test_malformed_public_metadata_fails_closed(doubles):
    result = run_step(
        doubles,
        "Run bounded canonical smoke locally",
        REMOTE_RUNS='{"workflow_runs":[{"path":null}]}',
    )
    assert result.returncode != 0
    assert not Path(doubles["CALLED"]).exists()


def test_pins_same_published_evalgate_in_both_rag_ci_paths():
    pin = "ae8d630dffe04963621c50602f1e91e9c01c1528"
    ci = (ROOT / ".github/workflows/ci.yml").read_text()
    assert f"ref: {pin}" in WORKFLOW and f"ref: {pin}" in ci
    assert "golden_harbordesk_v3_30" in ci
    assert "persist-credentials: false" in WORKFLOW
    assert "actions: read" in WORKFLOW
    assert "actions: write" not in WORKFLOW
    assert (
        WORKFLOW.index("name: Verify current main")
        < WORKFLOW.index("name: Check previous same-repository")
        < WORKFLOW.index("name: Choose evaluation route")
    )
