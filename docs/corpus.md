# Microsoft 10-K corpus and labels

The historical annual-report benchmark covers Microsoft Corporation's FY2024 and FY2025 reports. Its bundled snapshot contains eight original filing summaries and two audited income statement rows. Each note or row points to its page in a public PDF. The current public app uses the [HarborDesk document workspace](../data/evaluation/harbordesk_pack/README.md).

| Filing | Issuer filing | Indexed PDF edition | Physical income statement page | Local indexed span |
| --- | --- | --- | ---: | --- |
| FY2024 | [Investor filings](https://microsoft.gcs-web.com/sec-filings/sec-filing/10-k/0000950170-24-087843) · [SEC filing](https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm) | [FY2024 PDF](https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2024.pdf) | 56 | 1–111 |
| FY2025 | [Investor filings](https://microsoft.gcs-web.com/sec-filings/sec-filing/10-k/0000950170-25-100235) · [SEC filing](https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm) | [FY2025 PDF](https://annualreports.ai/wp-content/uploads/10k-form-microsoft-2025.pdf) | 49 | 1–106 |

Page numbers are one-based positions in the indexed PDF editions. The Microsoft investor site's FY2025 PDF shows the same consolidated income statement at physical page 50. The Qdrant benchmark uses the filing body, including financial statements and notes. It excludes post-signature exhibits.

| Indexed file | SHA-256 |
| --- | --- |
| FY2024 | `78faa7bf1e61c0f9cd70714f936268083e7259059b1d3d85b2916fde4bc8b8f1` |
| FY2025 | `383c9c4450384eacbe19d126d4a9a4d25f404e57bc07cdf5b707f8efae5a1f99` |

The [labeled questions](../data/evaluation/questions.jsonl) cover 5 calculations, 3 table lookups, 4 management discussion questions, 3 note disclosures, 2 cross-year questions, and 5 requests outside the corpus coverage. The labels were researched against the filings before collecting model answers. Page labels indicate evidence suitable for the requested question. Cross-year questions can require one page group per reporting year. The negative examples cover future or earlier periods, an unrelated issuer, and disclosures that are more granular than the filing reports.
