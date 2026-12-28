# Annual Report Desk Frontend

Minimal Vite + React 19 frontend (plain JSX and CSS, no external assets or fonts) for an annual-report RAG service.

## Scope

The UI is pre-configured for the fictional **Northstar Components** demo dataset covering **FY24** and **FY25** only. FY27 is intentionally absent to demonstrate missing-data handling.

## Configuration

- `VITE_API_BASE` (optional): Base URL for the backend API (for example `https://api.example.com`). When omitted or empty, requests go to same-origin `POST /api/chat`.

## Commands

```sh
npm install
npm run dev
npm test
npm run build
```

`npm test` runs `node --test tests/*.test.mjs` using only Node built-in modules.

## Backend SSE Contract

`POST /api/chat` with JSON body `{ question, company?, year? }` (`question` max 1000 chars):

- `event: status` — `{ "message": "..." }`
- `event: answer` — `{ "answer": "...", "citations": [{ "id", "kind", "title", "excerpt", "url?", "company?", "year?", "page?" }], "tools": [...] }`
- `event: error` — `{ "message": "..." }`
