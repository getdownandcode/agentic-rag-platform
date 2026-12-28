# Deployment

## Public demo

The existing Vercel Hobby project serves the React UI and FastAPI from one origin. It exposes the bundled Microsoft 10-K sample. Local workspaces provide uploads and persist files and indexes under `data/storage` by default. Serverless instances use temporary storage, so the public release keeps workspace mutations disabled with `RAG_UPLOADS_ENABLED=false`. [Vercel Functions runtimes](https://vercel.com/docs/functions/runtimes)

Verify the public release with `GET /health`, `GET /api/config`, and `GET /api/workspaces`. Confirm `uploads_enabled` is false. Ask a sample question, open its citation, and check that a workspace creation request returns HTTP 403. Private hosted uploads require authenticated workspace access, durable storage, and a background indexer.

Vercel Hobby includes 100 GB of fast data transfer and 1 million CDN requests per month. Usage can pause when an allowance is exhausted. See [Vercel Hobby](https://vercel.com/docs/plans/hobby) and [FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi).

Cloudflare Workers Free permits 100,000 requests per day with 10 ms CPU per request. Static assets fit that tier. Run the full Docling and BGE workloads in a separate Python process. See [Cloudflare Workers limits](https://developers.cloudflare.com/workers/platform/limits/).

## Full stack

Run `docker compose up -d` for local PostgreSQL and Qdrant, then configure the API and ingest reports locally. The Docker image serves the compiled web UI and the query API. Run Docling ingestion as a separate process with the `ingest` extra. For Qdrant Cloud, use a Free cluster and a collection-scoped API key. Its current allowance is one node with 0.5 vCPU, 1 GB memory, and 4 GB disk. Inactive clusters are suspended after one week and may be removed after four weeks. See [Qdrant Cloud cluster tiers](https://qdrant.tech/documentation/cloud/create-cluster/).

For AWS, create a zero-spend budget alert first and verify the account's active allowances and hard spend controls. A budget alert reports spending and does not cap charges by itself. Amplify Basic can host the built React app with an allowance that pauses at its limits. Its backend database is accessed through Amplify's managed interface. Keep the Python model service separately hosted unless the AWS account explicitly covers its compute and storage. See [Amplify pricing](https://aws.amazon.com/amplify/pricing/) and [AWS Free Tier tracking](https://docs.aws.amazon.com/awsaccountbilling/latest/aboutv2/tracking-free-tier-usage.html).

For a private corpus, restrict ingress with your identity provider, use HTTPS, and assign the API a PostgreSQL role with only the privileges it needs. Store credentials in the host secret manager. The public demo config assumes a public corpus, and has no tenant authorization layer.
