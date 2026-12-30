# Agentic RAG Platform

Upload documents, ask a question, and open the citation to check the answer. The platform searches the files you select, looks up CSV rows, and runs calculations when needed. It cites the supporting page, section, or row and says when it finds too little evidence to answer.

[Try the demo](#try-the-demo) → [Run locally](#run-locally) → [Ask your own documents](#ask-your-own-documents) → [Understand the pipeline](#understand-the-pipeline)

## Try the demo

Open the [live demo](https://agentic-rag-platform-zeta.vercel.app/) and choose **Find Enterprise pricing and seat minimum**, or ask this question.

> How much does the HarborDesk Enterprise Plan cost per seat per month, and what is the minimum seat count?

The answer is **$180 per seat per month with at least 100 seats**. Click the citation to see page 1 of the pricing PDF. HarborDesk is a fictional software company with five readable sources, including a contract addendum that changes the cancellation terms and a CSV you can ask the app to calculate from. [Browse the five sample documents](data/evaluation/harbordesk_pack/README.md).

To try your own files, choose **Use my files in the sandbox**. The public sandbox accepts up to six files of 4 MiB each, expires for app access after 15 minutes, and offers **Wipe**. Private Blob retention and deletion details are in the [deployment guide](docs/deployment.md#sandbox-limits--safeguards). Use non-sensitive files: questions and retrieved passages may be sent to the configured AI providers, including when running locally.

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node.js 24. Run these commands in a terminal.

```sh
git clone https://github.com/getdownandcode/agentic-rag-platform.git
cd agentic-rag-platform
uv sync --locked
npm ci --prefix frontend
npm run build --prefix frontend
cp .env.example .env
# Set a provider key in .env before starting.
uv run uvicorn app:app --port 8000
```

Open [localhost:8000](http://localhost:8000). Configure at least one provider key (Gemini, Groq, or OpenRouter) in `.env`. Uploads and the workspace index live in `data/storage/` by default. The app reports an error if no model is available by default. Set `RAG_ALLOW_EXTRACTIVE_FALLBACK=true` to enable a final, explicitly labeled citation-backed source answer after all live models fail. It is not presented as an LLM answer.

PDFs with embedded text use `pdftotext` (from `poppler-utils`) when available and fall back to the included `pypdf` parser. For advanced PDF parsing, install Docling with `uv sync --locked --extra ingest` and set `RAG_PDF_PARSER=docling`.

## Run with Docker

Build and start the single-container web UI and API (SQLite + bundled `potion-base-2m` embeddings, no external database required):

```sh
cp .env.example .env
# Add a provider key (and LOCAL_POSTGRES_PASSWORD for Compose file validation) in .env.
docker compose up --build app
```

Open [localhost:8000](http://localhost:8000). Uploads, indexes, accounts, and conversations persist in the `app-data` volume mounted at `/app/data/storage` (`RAG_STORAGE_DIR=/app/data/storage`).

- `pdftotext` (`poppler-utils`) and `pypdf` are included in the default image.
- To include optional Docling (`--extra ingest`) in the image, build with `INSTALL_INGEST=true docker compose build app` (or `docker build --build-arg INSTALL_INGEST=true .`) and set `RAG_PDF_PARSER=docling`.
- When running with `RAG_AUTH_ENABLED=true` behind a TLS-terminating reverse proxy, run `uvicorn` with `--proxy-headers` so `X-Forwarded-Proto: https` is honored for `Secure` session cookies.

## Ask your own documents

1. Open **Documents** and choose **Upload files** or **Upload folder**. The library accepts PDF, DOCX, Markdown, TXT, and CSV.
2. Wait for your files to show **Ready**. Check files to limit the search to them, or leave all boxes clear to search every ready file in the workspace.
3. Ask a question you can verify, such as “What are the cancellation terms? Cite the relevant section.”
4. Click an inline citation to see the excerpt and open the source at the referenced location.

You can also choose **Load HarborDesk sample** in an empty workspace.

## Understand the pipeline

The app parses uploaded files, splits their text into passages, and records where each passage came from. CSV uploads also provide rows for filtering and calculations.

When you ask a question, the agent searches your selected files using keyword and semantic retrieval, then calls table tools as needed. The bundled [Potion embedding model](src/agentic_rag/models/potion-base-2m/README.md) represents passages by meaning, so a question about cost can find a passage about expenses. The language model drafts a grounded answer; the API validates citations and streams the result. The UI shows the model that actually answered.

HarborDesk and uploaded workspaces use the same model-backed path. If Gemini is unavailable, the configured Groq and OpenRouter alternatives are tried. If none can produce a verified answer, the default is a clear error. The public demo opts into a final labeled offline source fallback, grounded in freshly retrieved evidence; it is never counted as live LLM generation by EvalGate.

Follow a request from [the React app](frontend/src/App.jsx) through [the FastAPI endpoints](src/agentic_rag/api.py) to [the workspace agent](src/agentic_rag/workspace_agent.py).

From here, you can [add a model or optional services](#customize-the-setup) or [run the tests and benchmark](#evaluate-changes).

## Customize the setup

Once the local workflow works, copy [`.env.example`](.env.example) to `.env` if you don't already have one. Restart the API after changing settings.

| If you want to | Configure |
| --- | --- |
| Choose a model | `RAG_LLM_PROVIDER=auto` tries Gemini, Groq, then OpenRouter as configured. Add `GEMINI_API_KEY`, `GROQ_API_KEY`, or `OPENROUTER_API_KEY` in `.env`. Choose a specific primary with `RAG_LLM_PROVIDER=groq`, for example. |
| Choose credential slot | Set `RAG_GEMINI_KEY_SLOT=2` and/or `RAG_GROQ_KEY_SLOT=2` to use configured `*_API_KEY_2` (or `*_API_KEY2`). Slots 1–3 are supported; slot 1 uses the original unnumbered key. By default each provider uses only its selected credential. Only for separately authorized accounts with independent quota, set `RAG_GEMINI_FALLBACK_SLOTS=1,3` or `RAG_GROQ_FALLBACK_SLOTS=1,2` to opt into those backup slots in order. The chain skips the selected slot, missing and duplicate credentials, and does not retry failed profiles during the same answer. |
| Enable external Qdrant hybrid search | Run `uv sync --locked --extra retrieval`. Uses [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), [`Qdrant/bm25`](https://huggingface.co/Qdrant/bm25), and optional [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base). Set `RAG_RETRIEVAL_MODE=hybrid` and `RAG_QDRANT_URL=http://127.0.0.1:6333`, then start Qdrant. |
| Use PostgreSQL for financial tables or chat history | Run `uv sync --locked --extra postgres`. Set `RAG_DATABASE_URL` for financial tables or `RAG_HISTORY_DATABASE_URL` to save conversations. Apply [`sql/schema.sql`](sql/schema.sql). |
| Run the annual-report agent with LangGraph | Run `uv sync --locked --extra graph` and set `RAG_ORCHESTRATOR=langgraph`. |

If you keep separate Gemini or Groq credentials, select the configured slot using `RAG_GEMINI_KEY_SLOT` or `RAG_GROQ_KEY_SLOT` (`1`, `2`, or `3`). Numbered keys accept either `KEY2` or `KEY_2`. If the credentials are for independently authorized accounts, explicitly configure ordered backup slots, for example `RAG_GEMINI_FALLBACK_SLOTS=3,1` and `RAG_GROQ_FALLBACK_SLOTS=2,1`. Auto mode walks the configured Gemini profiles first, then Groq and OpenRouter. A failed profile is not retried within the same question. The Auto menu and per-answer attempt trail show the route without exposing secrets.

For local PostgreSQL and Qdrant, set `LOCAL_POSTGRES_PASSWORD` in `.env` and run `docker compose up -d postgres qdrant`. The [deployment guide](docs/deployment.md#full-stack) covers the full stack and hosting requirements. Keep private documents in a local workspace unless the host has authenticated access and durable storage.

When developing the UI, run `npm run dev --prefix frontend` in a second terminal with the API still running on port 8000.

## Evaluate changes

After local setup, run the tests and the multi-domain regression suite.

```sh
uv run --no-sync pytest
npm test --prefix frontend
uv run --no-sync python scripts/evaluate_multi_domain.py --output /tmp/multi-domain-eval.json
```

The local suite covers 36 questions across operations, HR, legal documents, technical specifications, and inventory. Its deterministic runs test retrieval, tools and citation logic without spending provider quota; they are not live LLM scores. [EvalGate](https://github.com/getdownandcode/evalgate) separately tests live responses, supports any workspace with custom questions, and measures factual accuracy only where expected evidence and answers are supplied. The Microsoft filing benchmark remains available for historical comparison. [Read the results and reproduction steps](docs/evaluation.md).
