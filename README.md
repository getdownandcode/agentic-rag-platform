# Agentic RAG Platform

Upload PDFs, DOCX, plain text, Markdown, or CSV files into a workspace and ask questions across the selected documents. The agent searches passages, looks up table rows, and runs bounded calculations. Citations link to the original page, section, or row range. When the available evidence is insufficient, the agent can abstain.

The local app can use lexical retrieval and extractive answers without cloud credentials. The optional Microsoft Forms 10-K collection provides a sample and a real-report benchmark. See the [corpus and source editions](docs/corpus.md) and the [evaluation report](docs/evaluation.md).

## Project phase

| Phase | Status |
| --- | --- |
| 1. Workspace storage and ingestion | Implemented for local file and folder uploads |
| 2. Retrieval, table tools, and grounded answers | Implemented with workspace and document filters |
| 3. Library, chat, and citation previews | Implemented for the supported document formats |
| 4. End-to-end evaluation and public sample | Multi-domain regression suite and a separate real-report benchmark |
| 5. Private hosted workspaces | Pending authentication, per-user access, durable file and index storage, and background jobs |

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node.js 24.

```sh
uv sync --locked
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app:app --port 8000
```

Open [http://localhost:8000](http://localhost:8000), open the document library, and choose **Upload files** or **Upload folder**. Wait for indexing, select the documents you want to search, and open a citation to verify the evidence. The default local storage is `data/storage`. For PDFs, install Poppler's `pdftotext` or the optional Docling dependencies with `uv sync --locked --extra ingest`.

For frontend hot reload, run `npm run dev --prefix frontend` while Uvicorn is running. For the sample walkthrough, load the optional Microsoft collection and ask how its consolidated operating margin changed from FY24 to FY25.

## Full stack

1. Copy `.env.example` to `.env`. Set `LOCAL_POSTGRES_PASSWORD` and `RAG_DATABASE_URL`, then start the local stores with `docker compose up -d`. For your own data, load a CSV with columns `company,year,revenue,operating_profit,currency,unit` into `financials` using PostgreSQL `\copy`.
2. Install the required extras with `uv sync --locked --all-extras`. Run ingestion locally. The first run downloads public Docling and BGE model weights.
3. Set `RAG_RETRIEVAL_MODE=hybrid`, `RAG_QDRANT_URL=http://127.0.0.1:6333`, and optionally `RAG_RERANK=true`. Use `RAG_ORCHESTRATOR=langgraph` to run the same bounded agent with LangGraph.
4. Set `RAG_LLM_PROVIDER=gemini` with `GEMINI_API_KEY`, or `RAG_LLM_PROVIDER=groq` with `GROQ_API_KEY`. Set the corresponding model environment variable to override the default. Leave `RAG_LLM_PROVIDER=none` for deterministic extractive answers.
5. Set `RAG_HISTORY_DATABASE_URL` only if you want to retain questions and validated responses in PostgreSQL. Apply `sql/schema.sql` first and grant the history credential `INSERT` on `chat_history` and usage on its identity sequence. Keep the financial query credential read-only. Choose an appropriate retention policy for your deployment.

```sh
uv run --no-sync python -m agentic_rag.ingest \
  --pdf /path/to/microsoft-fy25.pdf --company 'Microsoft Corporation' --year 2025 \
  --source-url https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf \
  --qdrant-url http://127.0.0.1:6333
```

Download the PDF from the source URL before ingesting. Run the same command with the FY24 PDF and matching source URL for the second report. Use an HTTPS document URL visitors can access when indexing your own report. Maintain a versioned source URL and collection when replacing reports or changing embedding models. Ingestion uses stable chunk IDs so repeating an identical import updates the same points. The CLI reads Qdrant's optional credential from `QDRANT_API_KEY` by default, or from the variable named in `--qdrant-api-key-env`.

## Evaluation and tests

```sh
uv run --no-sync python scripts/evaluate_multi_domain.py --output /tmp/multi-domain-eval.json
uv run --no-sync python -m agentic_rag.evaluate_answers \
  --base-url http://localhost:8000 --dataset data/evaluation/questions.jsonl \
  --output /tmp/microsoft-answer-run.json
uv run --no-sync pytest
npm test --prefix frontend
```

The multi-domain suite creates isolated workspaces and exercises uploads, indexing, chat, and citation checks against test fixtures. The answer evaluator measures a running service against the labeled questions for the real Microsoft filings. See the [evaluation report](docs/evaluation.md) for retrieval measurements and scoring limitations.

## API and architecture

`GET /health` reports the configured provider and execution mode. `/api/workspaces` manages the library. `POST /api/chat` accepts `question`, a `workspace_id`, and optional `document_ids`. The SSE response sends status updates, then an `answer` with citations and tool traces or an `error` event.

- `ingest.py` extracts PDF layout and tables, preserves page provenance, and indexes passages in Qdrant.
- `retrieval.py` supports dense retrieval and hybrid RRF with optional BGE reranking. The sample corpus also has an in-process lexical retriever.
- `agent.py` bounds planner steps and tool calls. Its synthesis path verifies exact evidence excerpts before rendering them. `finance.py` runs predefined parameterized queries and decimal calculations.
- `frontend/` is the React chat and source viewer. `app.py` serves the built UI with FastAPI from the same origin.

See [deployment and free-tier notes](docs/deployment.md) for Vercel, AWS, Cloudflare, and Qdrant Cloud. Put a private deployment behind authentication before ingesting company data.
