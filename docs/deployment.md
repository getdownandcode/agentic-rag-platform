# Deployment

## Public demo

The existing Vercel Hobby project serves the React UI and FastAPI from one origin. It exposes two experiences:

- **HarborDesk sample (`sample`):** Read-only PDF, DOCX, Markdown, TXT, and CSV files served through the generic workspace API. Answers use deterministic excerpts and table tools and consume no model quota. Uploads, retries, and deletes are disabled for this workspace.
- **Temporary sandbox (`sb-<id>`):** Enabled by default when `VERCEL=1` and `RAG_UPLOADS_ENABLED` is not true (`RAG_SANDBOX_MODE`). Each visitor receives an HMAC-SHA256-signed `HttpOnly`, `SameSite=Lax` cookie (`rag_sandbox_sid`, `Secure` on HTTPS) isolating their ephemeral workspace under `/tmp/agentic-rag-storage`.

### Sandbox limits & safeguards

| Setting | Env variable | Default |
| --- | --- | --- |
| Sandbox TTL | `RAG_SANDBOX_TTL_SECONDS` | `900` (15 minutes, auto-purged on requests) |
| Max documents per session | `RAG_SANDBOX_MAX_DOCS` | `6` |
| Max upload size | `RAG_SANDBOX_MAX_UPLOAD_BYTES` | `4194304` (4 MiB, under Vercel's request limit) |
| Upload rate limit | `RAG_SANDBOX_UPLOADS_PER_WINDOW` | `10` per 15 min per IP hash & session |
| Chat rate limit | `RAG_SANDBOX_CHATS_PER_WINDOW` | `60` per 15 min per IP hash & session (HTTP `429` includes `Retry-After`) |
| Cookie signing secret | `RAG_SANDBOX_SECRET` | Random per process if unset (set a 32-byte secret in Vercel Production so cookies validate across instances) |

Because serverless background threads pause after the response finishes, sandbox uploads and retries index synchronously (`run_sync=True`). Visitors can wipe their sandbox immediately via **Wipe** in the Document Library (`POST /api/sandbox/reset`). Raw client IPs are never stored—rate-limit buckets use an HMAC-SHA256 hash keyed with `RAG_SANDBOX_SECRET`.

Storage on `/tmp` is ephemeral across cold starts and serverless instances, so **do not upload confidential or sensitive files to the public demo**. To return the public deployment to strict read-only mode, set both `RAG_UPLOADS_ENABLED=false` and `RAG_SANDBOX_MODE=false`.

Verify the public release with `GET /health`, `GET /api/config` (`sandbox_mode: true`), and `GET /api/workspaces` (returns `sample` and `sb-...` with `Set-Cookie: rag_sandbox_sid=...`). Confirm a sample question and citation work, `POST /api/workspaces/sample/documents` returns HTTP 403, uploading a small file into your `sb-...` indexes synchronously to `ready`, a second visitor cookie jar gets HTTP 404 on that workspace, and `POST /api/sandbox/reset` wipes it cleanly. [Vercel Functions runtimes](https://vercel.com/docs/functions/runtimes)

Deploy to the existing Vercel project (`agentic-rag-platform`, scope `getdownandcodes-projects`) from a `git archive HEAD` with the Vercel CLI. This keeps local `.env` files and workspace uploads out of the deployment.

Vercel Hobby includes 100 GB of fast data transfer and 1 million CDN requests per month. Usage can pause when an allowance is exhausted. See [Vercel Hobby](https://vercel.com/docs/plans/hobby) and [FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi).

Cloudflare Workers Free permits 100,000 requests per day with 10 ms CPU per request. Static assets fit that tier. Run the full Docling and BGE workloads in a separate Python process. See [Cloudflare Workers limits](https://developers.cloudflare.com/workers/platform/limits/).

## Full stack

Run `docker compose up -d` for local PostgreSQL and Qdrant, then configure the API and ingest reports locally. The Docker image serves the compiled web UI and the query API. Run Docling ingestion as a separate process with the `ingest` extra. For Qdrant Cloud, use a Free cluster and a collection-scoped API key. Its current allowance is one node with 0.5 vCPU, 1 GB memory, and 4 GB disk. Inactive clusters are suspended after one week and may be removed after four weeks. See [Qdrant Cloud cluster tiers](https://qdrant.tech/documentation/cloud/create-cluster/).

For AWS, create a zero-spend budget alert first and verify the account's active allowances and hard spend controls. A budget alert reports spending and does not cap charges by itself. Amplify Basic can host the built React app with an allowance that pauses at its limits. Its backend database is accessed through Amplify's managed interface. Keep the Python model service separately hosted unless the AWS account explicitly covers its compute and storage. See [Amplify pricing](https://aws.amazon.com/amplify/pricing/) and [AWS Free Tier tracking](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/tracking-free-tier-usage.html).

For a private corpus, restrict ingress with your identity provider, use HTTPS, and assign the API a PostgreSQL role with only the privileges it needs. Store credentials in the host secret manager. The public demo config assumes a public corpus, and has no tenant authorization layer.
