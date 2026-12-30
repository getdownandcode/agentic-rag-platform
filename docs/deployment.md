# Deployment

## Public demo

The existing Vercel Hobby project serves the React UI and FastAPI from one origin. It exposes two experiences:

- **HarborDesk sample (`sample`):** Read-only PDF, DOCX, Markdown, TXT, and CSV files served through the generic workspace API. Answers use semantic retrieval, table tools and the configured live LLM. The demo enables `RAG_ALLOW_EXTRACTIVE_FALLBACK=true` as an explicit, labeled offline source fallback when live providers fail; this is not a model-generated answer. Uploads, retries, and deletes are disabled for this workspace.
- **Temporary sandbox (`sb-<id>`):** Enabled by default when `VERCEL=1` and `RAG_UPLOADS_ENABLED` is not true (`RAG_SANDBOX_MODE`). Each visitor receives an HMAC-SHA256-signed `HttpOnly`, `SameSite=Lax` cookie (`rag_sandbox_sid`, `Secure` on HTTPS) isolating their workspace. Hosted request-local SQLite and originals are restored from private Vercel Blob snapshots; conditional writes fence concurrent mutations.

### Sandbox limits & safeguards

| Setting | Env variable | Default |
| --- | --- | --- |
| Sandbox TTL | `RAG_SANDBOX_TTL_SECONDS` | `900` (15 minutes of application access) |
| Max documents per session | `RAG_SANDBOX_MAX_DOCS` | `6` |
| Max upload size | `RAG_SANDBOX_MAX_UPLOAD_BYTES` | `4194304` (4 MiB, under Vercel's request limit) |
| Upload rate limit | `RAG_SANDBOX_UPLOADS_PER_WINDOW` | `10` per 15 min per IP hash & session |
| Chat rate limit | `RAG_SANDBOX_CHATS_PER_WINDOW` | `60` per 15 min per IP hash & session (HTTP `429` includes `Retry-After`) |
| Shared demo chat allowance | `RAG_SANDBOX_CHATS_PER_DAY` | `10` per UTC day |
| Shared model request allowance | `RAG_SANDBOX_MODEL_ATTEMPTS_PER_DAY` | `35` upstream HTTP attempts per UTC day |
| Shared upload allowance | `RAG_SANDBOX_UPLOADS_PER_DAY` | `8` per UTC day |
| Cookie signing secret | `RAG_SANDBOX_SECRET` | Require a stable secret in Vercel Production; use a random secret of at least 32 bytes |

Because serverless background threads pause after the response finishes, sandbox uploads and retries index synchronously (`run_sync=True`). Visitors can wipe their sandbox immediately via **Wipe** in the Document Library (`POST /api/sandbox/reset`). Raw client IPs are never stored—rate-limit buckets use an HMAC-SHA256 hash keyed with `RAG_SANDBOX_SECRET`.

Hosted storage and daily quota counters require the existing private Blob store (`BLOB_READ_WRITE_TOKEN`); live model calls fail closed if they cannot reserve quota. The app distinguishes its own daily or visitor allowance from provider-side failures; it will not call an app quota error proof that all provider profiles were exhausted. The app denies access after the 15-minute session window. Blob expiry schedules physical deletion after one full day, rounded to UTC midnight, with cleanup during the following day. Wipe immediately blocks access and replaces the snapshot with a content-free tombstone; it does not guarantee instant underlying storage reclamation. **Do not upload confidential or sensitive files to the public demo**: the configured AI providers receive questions and retrieved passages. To return the public deployment to strict read-only mode, set both `RAG_UPLOADS_ENABLED=false` and `RAG_SANDBOX_MODE=false`; live sample chat still requires the shared quota store. The deployed settings may configure different bounded allowances for a demo (currently 200 chats and 300 upstream attempts per UTC day). Daily allowances bound traffic, not provider billing: use free-only provider credentials and the hosting plan’s own usage limits.

Verify the public release with `GET /health`, `GET /api/config` (`sandbox_mode: true`), and `GET /api/workspaces` (returns `sample` and `sb-...` with `Set-Cookie: rag_sandbox_sid=...`). Confirm a sample question and citation work, `POST /api/workspaces/sample/documents` returns HTTP 403, uploading a small file into your `sb-...` indexes synchronously to `ready`, a second visitor cookie jar gets HTTP 404 on that workspace, and `POST /api/sandbox/reset` denies subsequent file access. Verify an answer event contains `answer_provider` and `answer_model`, rather than relying on the configured primary in `/api/config`. [Vercel Functions runtimes](https://vercel.com/docs/functions/runtimes)

Deploy to the existing Vercel project (`agentic-rag-platform`, scope `getdownandcodes-projects`) from a `git archive HEAD` with the Vercel CLI. This keeps local `.env` files and workspace uploads out of the deployment.

Vercel Hobby includes 100 GB of fast data transfer and 1 million CDN requests per month. Usage can pause when an allowance is exhausted. See [Vercel Hobby](https://vercel.com/docs/plans/hobby) and [FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi).

Cloudflare Workers Free permits 100,000 requests per day with 10 ms CPU per request. Static assets fit that tier. Run the full Docling and BGE workloads in a separate Python process. See [Cloudflare Workers limits](https://developers.cloudflare.com/workers/platform/limits/).

## Full stack

[`compose.yaml`](../compose.yaml) defines the standalone `app` service alongside optional `postgres` and `qdrant` services:

- Run `docker compose up --build app` (with `LOCAL_POSTGRES_PASSWORD` set in `.env` or your environment for Compose interpolation) to serve the compiled React UI and FastAPI backend on `127.0.0.1:8000` using SQLite and the bundled `potion-base-2m` embedder, with no dependency on Postgres or Qdrant.
- Run `docker compose up -d postgres qdrant` when you want external PostgreSQL financial tables or Qdrant hybrid retrieval.
- [`Dockerfile`](../Dockerfile) runs as non-root user `rag` (uid `10001`), installs `poppler-utils` (`pdftotext`) alongside `pypdf`, exposes a `HEALTHCHECK` against `http://127.0.0.1:8000/health`, and sets `RAG_STORAGE_DIR=/app/data/storage` backed by a persistent `VOLUME` (`app-data:/app/data/storage` in Compose).
- Pass `--build-arg INSTALL_INGEST=true` (or `INSTALL_INGEST=true` for Compose) to include the `ingest` extra (Docling) in the image, or run Docling ingestion as a separate process with `uv sync --locked --extra ingest`.

For Qdrant Cloud, use a Free cluster and a collection-scoped API key. Its current allowance is one node with 0.5 vCPU, 1 GB memory, and 4 GB disk. Inactive clusters are suspended after one week and may be removed after four weeks. See [Qdrant Cloud cluster tiers](https://qdrant.tech/documentation/cloud/create-cluster/).

For AWS, create a zero-spend budget alert first and verify the account's active allowances and hard spend controls. A budget alert reports spending and does not cap charges by itself. Amplify Basic can host the built React app with an allowance that pauses at its limits. Its backend database is accessed through Amplify's managed interface. Keep the Python model service separately hosted unless the AWS account explicitly covers its compute and storage. See [Amplify pricing](https://aws.amazon.com/amplify/pricing/) and [AWS Free Tier tracking](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/tracking-free-tier-usage.html).

For a private corpus, restrict ingress with your identity provider or enable the built-in account and workspace ownership layer (`RAG_AUTH_ENABLED=true`, `RAG_UPLOADS_ENABLED=true`), use HTTPS, and assign the API a PostgreSQL role with only the privileges it needs. Store credentials in the host secret manager. The public demo config assumes a public corpus and uses ephemeral anonymous sandboxes rather than permanent accounts.

## Permanent accounts & workspace ownership

When deploying for regular hosted multi-user use, enable permanent accounts and per-user workspace ownership instead of anonymous sandboxes:

| Setting | Env variable | Default | Notes |
| --- | --- | --- | --- |
| Enable accounts | `RAG_AUTH_ENABLED` | `false` | Requires authentication on all private workspace, document, conversation, and chat routes; takes precedence over `RAG_SANDBOX_MODE` when `RAG_UPLOADS_ENABLED=true` |
| Allow self-registration | `RAG_ALLOW_REGISTRATION` | `true` | Set to `false` for invite-only or pre-provisioned deployments (`POST /api/auth/register` returns HTTP `403`) |
| Session lifetime | `RAG_AUTH_SESSION_TTL_SECONDS` | `604800` (7 days) | Bounded between `300` and `2592000` (30 days); stored server-side as SHA-256 token hashes in `user_sessions` |
| Login rate limit | `RAG_AUTH_LOGIN_RATE_PER_WINDOW` | `20` | Per-IP-hash attempts per 15-minute window |
| Registration rate limit | `RAG_AUTH_REGISTER_RATE_PER_WINDOW` | `10` | Per-IP-hash attempts per 15-minute window |

Operational requirements for `RAG_AUTH_ENABLED=true`:

- **Explicit scope:** Authenticated `/api/chat` calls must include `workspace_id`; private workspaces must belong to the signed-in user. The explicit read-only `sample` workspace remains available in hosted demo mode. The unscoped legacy chat API remains available only with accounts disabled.
- **Trusted proxy identity:** Auth rate limits use the ASGI client address, not arbitrary `X-Forwarded-For`. Behind a reverse proxy, configure Uvicorn `--proxy-headers --forwarded-allow-ips=<trusted-proxy-addresses>` and prevent direct access around that proxy. Do not trust all peers on a publicly reachable API. Vercel uses its platform-overwritten `X-Vercel-Forwarded-For` header; otherwise the ASGI peer is used.

- **HTTPS:** Always terminate TLS in front of the API in production (and pass `--proxy-headers` to `uvicorn` behind a TLS-terminating reverse proxy). Session cookies (`rag_session`) use `HttpOnly`, `SameSite=Lax`, and set `Secure` automatically when `request.url.scheme == "https"` or `X-Forwarded-Proto: https`. Browser mutations under `/api/` also enforce a same-origin `Origin` / `Sec-Fetch-Site` check.
- **Persistent disk and backups:** Account records, hashed passwords (`scrypt`), session token hashes, workspaces, chunks, and conversations live in `RAG_WORKSPACE_DB_PATH` (default `<storage_dir>/platform.db`), and uploaded source files live under `<storage_dir>/files`. Mount persistent storage and schedule regular backups of both the SQLite database (using `.backup` or `VACUUM INTO`) and uploaded files directory.
- **Single-instance vs. multi-instance:** The built-in SQLite + local disk storage is intended for single-instance deployments (or single-writer container deployments with a persistent volume). Multi-instance horizontal production deployments require migrating account/workspace metadata and uploaded files to a shared relational database and shared object storage rather than a single local SQLite file.

## Release plus EvalGate

Every pushed main revision and PR runs both the canonical 15-case suite and the separately versioned 30-case HarborDesk v3 suite against **that checkout's real local RAG API**, using the exact pinned EvalGate revision and without provider calls. The `evalgate-offline` job fails if either suite fails its required gates; both suites require every labeled case to pass. The two JSON reports are uploaded separately even on failure. The older `scripts/check_evalgate_regression.py` comparator remains available for explicitly comparing historic 15-case reports, but CI no longer accepts any baseline exception. PRs never deploy to production or test the stale public alias. Offline checks evaluate retrieval, tools, and grounded synthesis; the separate live smoke verifies actual model responses after deployment.

For a local production release, first commit the reviewed changes and push main, then run:

```sh
uv run --no-sync python scripts/release.py
```

The helper uses the existing authenticated Vercel and GitHub CLIs. It deploys a Git archive of the exact pushed commit, not local environment files or user uploads; attaches the commit SHA; confirms the immutable production deployment is READY and that the public alias points to it; then checks whether the Git-linked Vercel status workflow already owns that exact release. When it does, the helper leaves it to that workflow rather than requesting a duplicate evaluation. If no status authority exists (for example, an unlinked CLI deployment), the helper requests one three-question live EvalGate smoke with the judge off and its cross-repository workflow refreshes the dashboard. A test failure is shown as a failure, not hidden. To retry the **dispatch only**, after verifying its deployment ID and before a newer release:

```sh
uv run --no-sync python scripts/release.py --notify-deployment dpl_EXACT_DEPLOYMENT_ID
```

An optional GitHub status-trigger workflow is configured for Vercel's successful production status. It verifies current main and the SHA actually served by the production alias, and deduplicates requests for that SHA. For end-to-end automatic dispatch on Git-linked Vercel deployments, configure **only** an EvalGate-repository fine-grained token with Actions: write permission as the RAG repository's `EVALGATE_DISPATCH_TOKEN` Actions secret. The standard workflow token is scoped to this RAG repository and cannot dispatch the separate EvalGate workflow. Without that optional token, the same successful-production status workflow instead runs one pinned, three-question canonical public EvalGate smoke **in the RAG repository**. It uses no judge or provider/observability credentials, verifies the served SHA before and after the run, and uploads the sanitized result as a RAG Actions artifact. Previous local and EvalGate attempts (including failures) are not repeated. The EvalGate dashboard cannot automatically mirror that cross-repository artifact without an authorized consumer; the optional cross-repository dispatch remains the route that refreshes Pages immediately. Never paste or commit a broad GitHub token.


### Docker runtime configuration

Compose loads the optional local `.env` at runtime (Docker Compose 2.24+); it is
never copied into the image. Provider keys, numbered-key aliases, selected and
fallback slots, model names, provider endpoints, and deadlines also accept shell
exports. Other supported `RAG_` settings can be set in `.env`. The named volume
always uses `/app/data/storage`; paths and service URLs in `.env` must refer to
container paths and hostnames (for example `postgres` or `qdrant`), not host-only
`127.0.0.1`. Do not publish the rendered Compose configuration: it contains secrets.
