# HarborDesk sample documents

HarborDesk is a fictional cloud software company. Its five original documents cover pricing, an amended contract, security policy, incident operations, and a cost ledger. Read the same files the assistant uses, or download them and test the upload workflow.

## Files (`files/`)

| File | Format | What it contains |
| --- | --- | --- |
| [Pricing and service levels](files/harbordesk-pricing-sla-2026.pdf) | PDF, 3 pages | Plan pricing, renewal terms, uptime credits, and response targets. Page 3 includes an untrusted draft note for testing. |
| [Enterprise addendum](files/harbordesk-enterprise-addendum.docx) | DOCX | Changes cancellation notice to 30 days and Severity 1 response to 30 minutes. Adds a 60-day JSON or CSV export window. |
| [Security handbook](files/harbordesk-security-handbook.md) | Markdown | Current and deprecated key policies, recovery objectives, and regional audit-log retention. |
| [Incident runbook](files/harbordesk-incident-runbook.txt) | TXT | Paging, 20-minute status updates, and a 72-hour postmortem deadline. |
| [Q3 cloud spend](files/harbordesk-q3-cloud-spend.csv) | CSV | Twelve rows with mixed currency formatting and casing, quoted commas, and a blank spacer row. |

## Ground-truth CSV math (`Decimal`)

- **Total (`monthly_cost_usd`):** `$14000.00` (avg `$1166.67`)
- **`prod`:** `$13071.00` | **`staging`:** `$929.00` | **Diff:** `$12142.00`
- **`us-east`:** `$8670.50` | **`eu-west`:** `$3340.50` | **`ap-south`:** `$1989.00` | **`us-east - eu-west`:** `$5330.00`
- **Max:** `postgres-primary` (`$3100.00`, physical row 4)
- **Min:** `qa-runner` (`$199.00`)

## Try it

Start in [the hosted HarborDesk workspace](https://agentic-rag-platform-zeta.vercel.app/) or load the sample in a local workspace. Try a question and follow the citation.

- **What does the Enterprise plan cost, and what is the minimum seat count?** Check page 1 of the pricing PDF for $180 per seat per month and at least 100 seats.
- **How much notice is required before cancellation at renewal?** Compare the standard 45 days in the PDF with the Enterprise override of 30 days in the DOCX.
- **What is the difference between the us-east and eu-west totals in the cloud-spend CSV?** Open the calculation to inspect the $8,670.50 and $3,340.50 totals and the $5,330 difference.

To test ingestion, choose **Documents → Upload folder** in your own workspace and select `data/evaluation/harbordesk_pack/files/`.

## Evaluate

[The full suite](questions.jsonl) has 20 cases. [The ten-case smoke suite](questions_10.jsonl) covers all five formats and checks question scope, contradictions, table math, and abstention. [See the evaluation report](../../../docs/evaluation.md).
