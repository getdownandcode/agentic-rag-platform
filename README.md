# Agentic RAG Platform

Ask questions about annual reports and financial tables. The answer shows the report page or financial row that supports each result. Operating margins and year-over-year changes are calculated from source rows using decimal arithmetic. Missing coverage produces an explicit abstention.

The starter corpus contains two fictional Northstar Components annual reports. It runs without cloud credentials. The same API supports Docling ingestion, Qdrant, PostgreSQL, Gemini or Groq, and an optional LangGraph runner.

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node.js 24.

```sh
uv sync --locked
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app:app --port 8000
```

Open [http://localhost:8000](http://localhost:8000). For frontend hot reload, run `npm run dev --prefix frontend` while Uvicorn is running. The Vite server proxies the API and demo files.

Try **How did Northstar Components' operating margin change from FY24 to FY25, and why?** The answer should show 18% to 21%, with the source rows and the FY25 report's management discussion. Ask for FY27 guidance to see how missing coverage is handled.

## Full stack

1. Copy `.env.example` to `.env`. Set `LOCAL_POSTGRES_PASSWORD` and `RAG_DATABASE_URL`, then start the local stores with `docker compose up -d`. The schema and fictional financial rows load on initial PostgreSQL startup. For your own data, load a CSV with columns `company,year,revenue,operating_profit,currency,unit` into `financials` using PostgreSQL `\copy`.
2. Install the required extras with `uv sync --locked --all-extras`. Run ingestion locally. The first run downloads public Docling and BGE model weights.
3. Set `RAG_RETRIEVAL_MODE=hybrid`, `RAG_QDRANT_URL=http://127.0.0.1:6333`, and optionally `RAG_RERANK=true`. Use `RAG_ORCHESTRATOR=langgraph` to run the same bounded agent with LangGraph.
4. Set `RAG_LLM_PROVIDER=gemini` with `GEMINI_API_KEY`, or `RAG_LLM_PROVIDER=groq` with `GROQ_API_KEY`. Set the corresponding model environment variable to override the default. Leave `RAG_LLM_PROVIDER=none` for deterministic extractive answers.
5. Set `RAG_HISTORY_DATABASE_URL` only if you want to retain questions and validated responses in PostgreSQL. Apply `sql/schema.sql` first and grant the history credential `INSERT` on `chat_history` and usage on its identity sequence. Keep the financial query credential read-only. Choose an appropriate retention policy for your deployment.

```sh
uv run --no-sync python -m agentic_rag.ingest \
  --pdf data/demo/northstar-fy25.pdf --company 'Northstar Components' --year 2025 \
  --source-url /demo/northstar-fy25.pdf --qdrant-url http://127.0.0.1:6333
```

Run the same command with the FY24 filename and year for the second report. Use an HTTPS document URL visitors can access when indexing your own report. Maintain a versioned source URL and collection when replacing reports or changing embedding models. Ingestion uses stable chunk IDs so repeating an identical import updates the same points. The CLI reads Qdrant's optional credential from `QDRANT_API_KEY` by default, or from the variable named in `--qdrant-api-key-env`.

## Evaluation and tests

```sh
uv run --no-sync python -m agentic_rag.benchmark \
  --eval-file data/demo/eval.jsonl --modes demo --k 1
uv run --no-sync python -m agentic_rag.benchmark \
  --eval-file data/demo/eval.jsonl --qdrant-url http://127.0.0.1:6333 \
  --modes dense,hybrid,hybrid_rerank --k 3 --warmup
uv run --no-sync pytest
npm test --prefix frontend
```

Benchmark after indexing both reports or the checked-in fixture chunks. Score by report page with hit rate and mean reciprocal rank. Five questions are a functional check. Compare accuracy on a larger held-out set before selecting production retrieval settings.

## API and architecture

`GET /health` reports the configured provider and execution mode. `POST /api/chat` accepts `question`, optional `company`, and optional numeric `year`. The SSE response sends status updates, then an `answer` with verified citations and tool traces or an `error` event. The API finishes validating the answer before streaming it to the client.

- `ingest.py` extracts PDF layout and tables, preserves page provenance, and indexes passages in Qdrant.
- `retrieval.py` supports dense retrieval and hybrid RRF with optional BGE reranking. The sample corpus also has an in-process lexical retriever.
- `agent.py` bounds planner steps and tool calls. Its synthesis path verifies exact evidence excerpts before rendering them. `finance.py` runs predefined parameterized queries and decimal calculations.
- `frontend/` is the React chat and source viewer. `app.py` serves the built UI with FastAPI from the same origin.

See [deployment and free-tier notes](docs/deployment.md) for Vercel, AWS, Cloudflare, and Qdrant Cloud. Put a private deployment behind authentication before ingesting company data.
