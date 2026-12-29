# Agentic RAG Platform

Upload documents, ask a question, and open the citation to check the answer. The platform searches the files you select, looks up CSV rows, and runs calculations when needed. It cites the supporting page, section, or row and says when it finds too little evidence to answer.

[Try the demo](#try-the-demo) → [Run locally](#run-locally) → [Ask your own documents](#ask-your-own-documents) → [Understand the pipeline](#understand-the-pipeline)

## Try the demo

Open the [live demo](https://agentic-rag-platform-zeta.vercel.app/) and choose **Find Enterprise pricing and seat minimum**, or ask this question.

> How much does the HarborDesk Enterprise Plan cost per seat per month, and what is the minimum seat count?

The answer is **$180 per seat per month with at least 100 seats**. Click the citation to see page 1 of the pricing PDF. HarborDesk is a fictional software company with five readable sources, including a contract addendum that changes the cancellation terms and a CSV you can ask the app to calculate from. [Browse the five sample documents](data/evaluation/harbordesk_pack/README.md).

To try your own files, choose **Use my files in the sandbox**. The public sandbox accepts up to six files of 4 MiB each, expires after 15 minutes, and offers **Wipe**. Use non-sensitive files in the public sandbox and run the workspace locally for private data.

## Run locally

Install Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node.js 24. Run these commands in a terminal.

```sh
git clone https://github.com/getdownandcode/agentic-rag-platform.git
cd agentic-rag-platform
uv sync --locked
npm ci --prefix frontend
npm run build --prefix frontend
uv run uvicorn app:app --port 8000
```

Open [localhost:8000](http://localhost:8000). A fresh checkout uses local search and source excerpts without API keys. Uploads and the workspace index live in `data/storage/` by default.

PDFs with embedded text work with the included pypdf parser. Poppler is used when available. For advanced PDF parsing, install Docling with `uv sync --locked --extra ingest` and set `RAG_PDF_PARSER=docling`.

## Ask your own documents

1. Open **Documents** and choose **Upload files** or **Upload folder**. The library accepts PDF, DOCX, Markdown, TXT, and CSV.
2. Wait for your files to show **Ready**. Check files to limit the search to them, or leave all boxes clear to search every ready file in the workspace.
3. Ask a question you can verify, such as “What are the cancellation terms? Cite the relevant section.”
4. Click an inline citation to see the excerpt and open the source at the referenced location.

You can also choose **Load HarborDesk sample** in an empty workspace.

## Understand the pipeline

The app parses uploaded files, splits their text into passages, and records where each passage came from. CSV uploads also provide rows for filtering and calculations.

When you ask a question, the agent searches your selected scope and calls table tools as needed. The answer uses retrieved evidence, and the API streams its progress and sends the final answer with citations. React renders those citations as links to the evidence. When a language model contributes to an answer, its name appears below the response.

The public HarborDesk workspace uses the same document index and answer path as uploads, with deterministic source excerpts and table tools. This lets anyone use the sample without consuming model quota. Local and sandbox workspaces can use the configured model.

Follow a request from [the React app](frontend/src/App.jsx) through [the FastAPI endpoints](src/agentic_rag/api.py) to [the workspace agent](src/agentic_rag/workspace_agent.py).

From here, you can [add a model or optional services](#customize-the-setup) or [run the tests and benchmark](#evaluate-changes).

## Customize the setup

Once the local workflow works, copy [`.env.example`](.env.example) to `.env` if you don't already have one. Restart the API after changing settings.

| If you want to | Configure |
| --- | --- |
| Draft answers with a model | Set `RAG_LLM_PROVIDER=gemini` and `GEMINI_API_KEY`, or `RAG_LLM_PROVIDER=groq` and `GROQ_API_KEY`. Optionally set `RAG_GEMINI_MODEL` or `RAG_GROQ_MODEL`. |
| Enable hybrid search | Run `uv sync --locked --extra retrieval`. Uses [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5), [`Qdrant/bm25`](https://huggingface.co/Qdrant/bm25), and optional [`BAAI/bge-reranker-base`](https://huggingface.co/BAAI/bge-reranker-base). Set `RAG_RETRIEVAL_MODE=hybrid` and `RAG_QDRANT_URL=http://127.0.0.1:6333`, then start Qdrant. |
| Use PostgreSQL for financial tables or chat history | Run `uv sync --locked --extra postgres`. Set `RAG_DATABASE_URL` for financial tables or `RAG_HISTORY_DATABASE_URL` to save conversations. Apply [`sql/schema.sql`](sql/schema.sql). |
| Run the annual-report agent with LangGraph | Run `uv sync --locked --extra graph` and set `RAG_ORCHESTRATOR=langgraph`. |

For local PostgreSQL and Qdrant, set `LOCAL_POSTGRES_PASSWORD` in `.env` and run `docker compose up -d`. The [deployment guide](docs/deployment.md#full-stack) covers the full stack and hosting requirements. Keep private documents in a local workspace unless the host has authenticated access and durable storage.

When developing the UI, run `npm run dev --prefix frontend` in a second terminal with the API still running on port 8000.

## Evaluate changes

After local setup, run the tests and the multi-domain regression suite.

```sh
uv run --no-sync pytest
npm test --prefix frontend
uv run --no-sync python scripts/evaluate_multi_domain.py --output /tmp/multi-domain-eval.json
```

The local suite covers 36 questions across operations, HR, legal documents, technical specifications, and inventory. EvalGate uses a separate 10-question HarborDesk smoke run for the public app, with automated fact, citation, retrieval, tool, and abstention checks. The Microsoft filing benchmark remains available for historical comparison. [Read the results and reproduction steps](docs/evaluation.md).
