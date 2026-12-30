"""Deploy an exact pushed main revision and trigger the public EvalGate smoke workflow."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
TARGET = "https://agentic-rag-platform-zeta.vercel.app"
PROJECT = "agentic-rag-platform"
SCOPE = "getdownandcodes-projects"
VERCEL = ("npx", "--yes", "vercel@69.10.0")
DISPATCH_REPO = "repos/getdownandcode/evalgate/dispatches"


def command(*args: str, cwd: Path = ROOT, stdin: str | None = None) -> str:
    result = subprocess.run(
        args, cwd=cwd, input=stdin, text=True, stdout=subprocess.PIPE, check=True
    )
    return result.stdout.strip()


def vc(*args: str, cwd: Path = ROOT) -> str:
    return command(*VERCEL, *args, "--scope", SCOPE, cwd=cwd)


def clean_pushed_revision() -> str:
    if command("git", "status", "--porcelain"):
        raise ValueError("Commit your working changes before releasing.")
    if command("git", "branch", "--show-current") != "main":
        raise ValueError("Only reviewed main can be released.")
    revision = command("git", "rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Invalid Git revision.")
    remote = command("git", "ls-remote", "origin", "refs/heads/main").split()
    if not remote or remote[0] != revision:
        raise ValueError("Push the reviewed main revision before releasing it.")
    return revision


def validate_archive(names: list[str]) -> None:
    for raw in names:
        member = Path(raw)
        if (
            any(part.startswith(".env") and part != ".env.example" for part in member.parts)
            or member.parts[:2] == ("data", "storage")
            or ".vercel" in member.parts
        ):
            raise ValueError(
                "Release archive contains a tracked environment, deployment state or uploads directory."
            )


def deployment_url(output: str) -> str:
    try:
        payload = json.loads(output)
    except json.JSONDecodeError:
        payload = None
    if isinstance(payload, dict):
        nested = payload.get("deployment")
        candidate = (nested.get("url") if isinstance(nested, dict) else None) or payload.get("url")
    else:
        candidate = output.splitlines()[-1] if output else ""
    if isinstance(candidate, str) and candidate and not candidate.startswith("https://"):
        candidate = "https://" + candidate
    url = urlsplit(candidate or "")
    if (
        url.scheme != "https"
        or not url.hostname
        or not url.hostname.endswith(".vercel.app")
        or url.path not in ("", "/")
        or url.query
        or url.fragment
        or url.username
        or url.password
    ):
        raise ValueError("Vercel did not return an immutable deployment URL.")
    return candidate


def deploy_archive(revision: str) -> str:
    with TemporaryDirectory(prefix="rag-release-") as tmp:
        folder = Path(tmp)
        archive = folder / "release.tar"
        source = folder / "source"
        source.mkdir()
        command("git", "archive", "--format=tar", f"--output={archive}", revision)
        with tarfile.open(archive) as tar:
            validate_archive(tar.getnames())
            tar.extractall(source, filter="data")
        # The release archive contains tracked source only, not .env or local uploads.
        vc("link", "--yes", "--project", PROJECT, cwd=source)
        # Linking can create an OIDC-bearing local env file; never upload it.
        (source / ".env.local").unlink(missing_ok=True)
        output = vc(
            "deploy",
            "--prod",
            "--yes",
            "--json",
            "--meta",
            f"ragRevision={revision}",
            "--env",
            f"RAG_RELEASE_REVISION={revision}",
            cwd=source,
        )
    return deployment_url(output)


def verify_release(deployed: dict, alias: dict, revision: str) -> str:
    deployment_id = deployed.get("id")
    if not isinstance(deployment_id, str) or not re.fullmatch(r"dpl_[A-Za-z0-9]+", deployment_id):
        raise ValueError("Missing or invalid immutable Vercel deployment ID.")
    if any(
        item.get("readyState") != "READY"
        or item.get("target") != "production"
        or item.get("name") != PROJECT
        for item in (deployed, alias)
    ):
        raise ValueError("Production build has not reached READY on the expected project.")
    if alias.get("id") != deployment_id:
        raise ValueError("Production alias does not point to this exact deployment.")
    if (deployed.get("meta") or {}).get("ragRevision") != revision:
        raise ValueError(
            "Deployment is not tagged with this exact Git revision; refusing to evaluate older or unverified code."
        )
    return deployment_id


def dispatch_payload(revision: str, deployment_id: str) -> dict:
    return {
        "event_type": "target-deployed",
        "client_payload": {
            "target_url": TARGET,
            "label": f"RAG {revision} · production smoke",
            "rag_revision": revision,
            "deployment_id": deployment_id,
        },
    }


def verify_runtime_revision(revision: str) -> None:
    with urlopen(TARGET + "/api/config", timeout=10) as response:
        actual = json.load(response).get("deployment_revision")
    if actual != revision:
        raise ValueError(
            "Public application runtime does not yet report the exact deployed revision."
        )


def release(existing_id: str | None = None) -> str:
    revision = clean_pushed_revision()
    # Check the local user's existing GitHub authentication before creating a release.
    command("gh", "auth", "status", "--hostname", "github.com")
    if existing_id:
        if not re.fullmatch(r"dpl_[A-Za-z0-9]+", existing_id):
            raise ValueError("--notify-deployment requires an immutable dpl_ ID.")
        deployment = existing_id
    else:
        deployment = deploy_archive(revision)
    inspected = json.loads(vc("inspect", deployment, "--wait", "--timeout=5m", "--json"))
    actual_id = inspected.get("id")
    if not isinstance(actual_id, str) or not re.fullmatch(r"dpl_[A-Za-z0-9]+", actual_id):
        raise ValueError("Vercel did not return a valid deployment ID.")
    actual = json.loads(vc("api", f"/v13/deployments/{actual_id}"))
    alias = json.loads(vc("inspect", TARGET, "--json"))
    verified_id = verify_release(actual, alias, revision)
    verify_runtime_revision(revision)
    print(f"Production deployment {verified_id} verified for {revision[:8]}.")
    # Git-linked Vercel status is the primary release evaluation authority.
    # If a status workflow exists for this exact main revision, the legacy
    # local helper must not send a second cross-repository request.
    status_runs = command(
        "gh",
        "api",
        "--paginate",
        f"repos/getdownandcode/agentic-rag-platform/actions/workflows/evalgate-production.yml/runs?event=status&head_sha={revision}&per_page=100",
        "--jq",
        '.workflow_runs[] | select(.status != "completed" or .conclusion != "skipped") | .id',
    ).strip()
    if status_runs:
        print("The exact RAG production status workflow already owns this release evaluation.")
        return verified_id
    titles = command(
        "gh",
        "api",
        "--paginate",
        "repos/getdownandcode/evalgate/actions/workflows/eval-gate.yml/runs?per_page=100",
        "--jq",
        ".workflow_runs[].display_title",
    ).splitlines()
    if any(title.startswith(f"RAG {revision} · production ") for title in titles):
        print("This revision already has a requested live smoke; not dispatching again.")
        return verified_id
    command(
        "gh",
        "api",
        "--method",
        "POST",
        DISPATCH_REPO,
        "--input",
        "-",
        stdin=json.dumps(dispatch_payload(revision, verified_id)),
    )
    print(
        "Requested one live three-case EvalGate smoke run. Monitor the EvalGate Actions/dashboard for its actual result."
    )
    return verified_id


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notify-deployment",
        help="Verify and dispatch an already released tagged deployment by dpl_ ID, without deploying again.",
    )
    args = parser.parse_args()
    try:
        release(args.notify_deployment)
    except (ValueError, subprocess.CalledProcessError, OSError) as exc:
        print(f"Release or smoke dispatch failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
