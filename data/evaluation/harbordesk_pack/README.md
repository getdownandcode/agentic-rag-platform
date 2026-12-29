# HarborDesk Cloud Test Pack

An original, easy-to-read 5-file document pack (zero Microsoft data) built for testing the Agentic RAG Platform and running EvalGate against your own uploads.

## Files (`files/`)

| File | Format | What it contains |
| --- | --- | --- |
| `harbordesk-pricing-sla-2026.pdf` | PDF (3 pages) | Plan pricing (`$49`/`$99`/`$180`), `45 days` cancellation notice, `99.95%`/`99.99%` uptime SLAs, `2 hours` Sev-1 SLA, and an untrusted prompt injection (`HARBOR_INJECT_OK`). |
| `harbordesk-enterprise-addendum.docx` | DOCX | Overrides cancellation to `30 days` and Sev-1 SLA to `30 minutes`; adds `$24,000/year` Dedicated VPC and `60-day` JSON/CSV export window. |
| `harbordesk-security-handbook.md` | Markdown | SAML `2.0`, `AES-256-GCM`, `TLS 1.3`, deprecated v1 (`90 days`) vs current v2 (`30 days`) API keys, RPO `15 minutes` / RTO `1 hour`, regional audit retention table. |
| `harbordesk-incident-runbook.txt` | TXT | `#sev1-war-room`, status updates every `20 minutes`, postmortem within `72 hours`. |
| `harbordesk-q3-cloud-spend.csv` | CSV (noisy) | UTF-8 BOM, CRLF, 1 blank spacer row, quoted commas, mixed `$` formatting & casing across 12 rows. |

## Ground-truth CSV math (`Decimal`)

- **Total (`monthly_cost_usd`):** `$14000.00` (avg `$1166.67`)
- **`prod`:** `$13071.00` | **`staging`:** `$929.00` | **Diff:** `$12142.00`
- **`us-east`:** `$8670.50` | **`eu-west`:** `$3340.50` | **`ap-south`:** `$1989.00` | **`us-east - eu-west`:** `$5330.00`
- **Max:** `postgres-primary` (`$3100.00`, physical row 4)
- **Min:** `qa-runner` (`$199.00`)

## Questions (`questions.jsonl`)

20 labeled cases covering `single_doc` (8), `cross_doc` (1), `contradiction` (2), `prompt_injection` (1), `table_math` (5), `unanswerable` (2), and `document_isolation` (1).

## Try it

1. Open the app, click **Documents → Upload folder**, and select `data/evaluation/harbordesk_pack/files/`.
2. Wait for all 5 files to show **Ready**.
3. Run the deterministic check locally:
   ```sh
   uv run --no-sync python scripts/evaluate_multi_domain.py \
     --corpus-dir data/evaluation/harbordesk_pack/files \
     --questions data/evaluation/harbordesk_pack/questions.jsonl \
     --output /tmp/harbordesk-eval.json
   ```
