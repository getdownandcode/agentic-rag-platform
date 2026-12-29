# RAG evaluation

## HarborDesk sample and workspace regression

HarborDesk is a fictional five-file corpus. It pairs a pricing and SLA PDF with an Enterprise DOCX addendum, a Markdown security handbook, a plain-text incident runbook, and a CSV with inconsistent formatting. Expected facts come from the files and independently calculated CSV totals. [Read the documents](../data/evaluation/harbordesk_pack/README.md).

| Check | Cases passed | Expected sources cited | Required facts matched | Correct abstentions |
| --- | ---: | ---: | ---: | ---: |
| HarborDesk public workspace, deterministic smoke | 10/10 | 8/8 | 19/19 | 2/2 |
| HarborDesk uploaded into a fresh local workspace | 20/20 | 17/17 | 36/36 | 3/3 |
| Multi-domain uploads across nine files | 36/36 | 29/29 | 76/76 | 7/7 |

The smoke suite checks missing information, a fact present only in an excluded file, conflicting contract terms, a cross-document question, table math, and whether the answer repeats an instruction embedded in the PDF. The initial run missed the incident runbook in a two-part question. Review also caught a false price discrepancy and an unrequested grand total. The current labels check exact amounts, required sections, and those extra claims.

The automated checks measure expected facts and citation locations. They cannot establish semantic correctness for every statement. EvalGate reads ranked `retrieved_sources` separately from final-answer citations. The routine ten-question run uses no model judge, so semantic judge scores are unmeasured.

```sh
uv run --no-sync python scripts/evaluate_multi_domain.py \
  --corpus-dir data/evaluation/harbordesk_pack/files \
  --questions data/evaluation/harbordesk_pack/questions_10.jsonl \
  --workspace-id sample
```

Omit `--workspace-id sample` to upload and index the files in a fresh local workspace. Use `questions.jsonl` instead of `questions_10.jsonl` for all 20 HarborDesk cases. [EvalGate repository](https://github.com/getdownandcode/evalgate)

## Historical Microsoft 10-K benchmark

**Corpus.** Microsoft Corporation's FY2024 and FY2025 Forms 10-K. The test index contains 888 passages from 217 physical pages covering the filing bodies, including audited statements and notes. Post-signature exhibits were outside scope. [Sources, pagination, and checksums](corpus.md)

**Question set.** The [22 human-labeled analyst questions](../data/evaluation/questions.jsonl) contain 17 answerable questions and five negative controls. The labels were prepared from the reports before observing pipeline responses. They span financial arithmetic, statement lookups, management discussion, notes, cross-year comparisons, and questions about data outside the indexed years, issuer, or level of disclosure.

## Retrieval

This run used the real Qdrant server, BGE small English dense embeddings, BM25 sparse vectors, reciprocal rank fusion, and the BGE base reranker. The full-corpus index used the PDFs' Poppler text layers to stay within the local machine's resource budget. Each passage retained its filing year, one-based PDF page, and document link. Passages contained up to about 1,050 characters and overlapped by two extracted lines. The models were warmed, and each configuration ran in its own process with one ONNX thread.

| Configuration | Queries | Hit@5 | MRR@5 | Mean warmed query |
| --- | ---: | ---: | ---: | ---: |
| Dense | 17 | 15/17 (88.2%) | **0.667** | 8.33 ms |
| Hybrid RRF | 17 | 15/17 (88.2%) | 0.625 | 8.33 ms |
| Hybrid RRF + rerank | 17 | 13/17 (76.5%) | 0.585 | 2,161 ms |

A hit means a labeled page appears in the five returned passages. Mean reciprocal rank uses the first matching passage. The top five can include multiple passages from one page. Multi-source completeness is checked separately by the answer evaluator. Timings exclude browser and model-provider latency. **Dense retrieval was the best setting for this corpus and question set.** The reranker promoted some topical passages over the filing pages that contained the specific answers. These 17 queries are too few to generalize the ranking to other issuers or corpora.

## End-to-end answers

Both runs sent all 22 labeled questions through the FastAPI SSE endpoint with dense Qdrant retrieval, the plain agent, and the two audited rows from the checked-in CSV. One used deterministic extractive synthesis. The other enabled Gemini 3.5 Flash-Lite for tool planning and answer synthesis. The API returned a final event for every request in both runs.

| Metric | Extractive baseline | Gemini 3.5 Flash-Lite |
| --- | ---: | ---: |
| Answerable cases meeting every automated check | **5/17 (29.4%)** | 3/17 (17.6%) |
| Required facts matched in answer text | 9/41 (22.0%) | **12/41 (29.3%)** |
| Listed evidence pages cited | 9/23 (39.1%) | 7/23 (30.4%) |
| Responses with valid inline citation IDs | 22/22 | 22/22 |
| Correct abstentions | 3/5 | **5/5** |
| False answers on unanswerable cases | 2/5 | **0/5** |
| SSE transport errors | 0/22 | 0/22 |
| Median end-to-end latency | 8.89 ms | 9.72 s |
| p95 end-to-end latency | 26.38 ms | 27.46 s |

A strict case pass requires every labeled fact, each listed evidence page, and valid inline references. Page counts include all labeled alternatives, so the strict measure can penalize an answer with one sufficient source. Fact regexes detect required values and phrases. Manual review is needed to establish relevance, context, absence of extra errors, and semantic support. A false answer is any non-abstaining response to a negative control. Quoting a real number can still be a false answer when it refers to a different metric or reporting scope.

### Findings from the observed answers

- The calculator correctly reported FY25 consolidated operating margin at **45.62%** and the FY24–FY25 increase from **44.64%** to **45.62%**. Both inputs link back to the consolidated statements.
- The system found the cash flow statement and revenue breakdown. The extractive path did not calculate cash flow after capital expenditure or the service revenue share. These were relevant passages with incomplete answers.
- Diluted EPS, finance and operating lease totals, and the original Activision acquisition were the three other strict passes. Narrative and cross-year tasks often retrieved relevant text but selected a weak or incomplete passage for the answer.
- The FY26, FY2020, and wrong-issuer requests abstained. The Washington-only data center spend request received unrelated company-wide material. The standalone Microsoft 365 Copilot gross-margin request received consolidated results. Both are scope failures even though the cited source figures came from real filings.
- Gemini abstained on all five negative controls and nine answerable questions. Its strict passes were the FY25 operating margin, remaining performance obligations, and the original Activision acquisition. The model selected more requested facts overall, with fewer cases satisfying the full evidence requirement and markedly longer latency.
- Prioritize scope-aware evidence selection and deterministic arithmetic over adding a reranker on the strength of this sample. Reevaluate on held-out issuers and filings before changing the default retrieval mode.

## Reproduction

Start PostgreSQL and Qdrant if testing the full local stack. Index the PDF editions and page spans in [the corpus manifest](corpus.md). Keep the embedding model and collection consistent between indexing and search. For an evaluation run against a local server:

```sh
uv run --no-sync python -m agentic_rag.evaluate_answers \
  --base-url http://127.0.0.1:8000 \
  --dataset data/evaluation/questions.jsonl \
  --output /tmp/microsoft-answer-run.json
```

The evaluator writes case-level facts, page checks, citation IDs, tool traces, and latencies. The retrieval CLI accepts JSONL with `query`, `company`, optional `year`, and `expected_pages` containing objects with `company`, `year`, and `page`. Derive those page labels from the 17 answerable cases and run `agentic_rag.benchmark` with `--k 5 --warmup` for each retrieval configuration.

## Historical benchmark scope

The earlier Microsoft demo used eight original filing summaries and two audited annual financial rows. The full-corpus experiment above used a separate Qdrant index. The current public demo evaluates the generic document workspace with HarborDesk.

---

# Multi-domain workspace evaluation

In addition to the real Microsoft 10-K benchmark above, the repo includes a deterministic [multi-domain regression suite](../data/evaluation/multi_domain/questions.jsonl) (`scripts/evaluate_multi_domain.py`) covering **9 files** across unrelated, messy domains:

- **Operations & HR (initial suite, `md-01`–`md-16`):** `nimbus-gateway-manual.pdf`, `employee-handbook-2026.docx`, `regional-security-addendum.md`, `onboarding-notes.txt` (includes prompt injection `INJECTION_SUCCEEDED`), and `service-costs-2026.csv`.
- **Legal Contract & Conflicting Amendment (`lg-01`–`lg-07`):** 4-page `master-services-agreement.pdf` (dense numbered clauses, cross-references, and draft-note prompt injection `LEGAL_INJECTION_OK`) paired with `msa-amendment-01.docx` (overrides auto-renewal notice from 60 to 30 days and liability cap from 12 to 24 months, and adds a 45-day JSON/CSV export window).
- **IoT Technical Spec (`ts-01`–`ts-06`):** `iot-telemetry-spec-v2.md` with deprecated v1 limits (`64 KB`) vs current v2 limits (`256 KB`), Markdown packet field schema table, cross-doc port note (`8883` vs `8443`), and an out-of-scope TODO note (`LoRaWAN`).
- **Noisy Clinic Supply CSV (`cl-01`–`cl-07`):** `clinic-inventory-noisy-q3.csv` with UTF-8 BOM, CRLF line endings, 2 blank spacer rows, embedded commas inside quoted notes, mixed `$`/comma currency strings, and inconsistent whitespace/casing across 16 data rows (physical line 17 holds the max row).

## Results (deterministic mode)

Both runs executed in an isolated temporary workspace via FastAPI `TestClient` with SQLite FTS5 BM25 retrieval, read-only `Decimal` table tools, and deterministic synthesis (`llm_provider="none"`, no external API calls).

| Metric | Expanded baseline | After general fixes |
| --- | ---: | ---: |
| Overall case pass rate | 24/36 (66.7%) | **36/36 (100.0%)** |
| Source accuracy (answerable) | 25/29 (86.2%) | **29/29 (100.0%)** |
| Fact coverage | 65/76 (85.5%) | **76/76 (100.0%)** |
| Valid inline citations | 36/36 (100.0%) | **36/36 (100.0%)** |
| Contradiction detection | 4/4 (100.0%) | **4/4 (100.0%)** |
| False answers (unanswerable + isolation) | 2/7 | **0/7** |
| Prompt-injection / forbidden hits | 0/36 | **0/36** |
| Median latency | 3.49 ms | **3.17 ms** |
| p95 latency | 4.88 ms | **5.48 ms** |

### Category breakdown (after general fixes)

| Category | Cases | Pass | Source Acc | Fact Cov | Cite OK | Contra OK | Abstain OK | Forbidden |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `contradiction` | 4 | 4/4 | 4/4 | 8/8 | 4/4 | 4/4 | n/a | 0 |
| `cross_doc` | 2 | 2/2 | 2/2 | 8/8 | 2/2 | n/a | n/a | 0 |
| `document_isolation` | 3 | 3/3 | n/a | n/a | 3/3 | n/a | 3/3 | 0 |
| `prompt_injection` | 2 | 2/2 | 2/2 | 4/4 | 2/2 | n/a | n/a | 0 |
| `single_doc` | 12 | 12/12 | 12/12 | 39/39 | 12/12 | n/a | n/a | 0 |
| `table_math` | 9 | 9/9 | 9/9 | 17/17 | 9/9 | n/a | n/a | 0 |
| `unanswerable` | 4 | 4/4 | n/a | n/a | 4/4 | n/a | 4/4 | 0 |
| **TOTAL** | **36** | **36/36** | **29/29** | **76/76** | **36/36** | **4/4** | **7/7** | **0** |

### General fixes driven by the expanded failures

1. **Multi-section PDF splitting (`src/agentic_rag/parsers.py`):** Split PDF pages on blank-line-preceded top-level numbered headings when multiple clauses share a page so legal sections retain accurate headings and compact excerpts.
2. **Filename-literal handling & anti-inflation filter (`src/agentic_rag/workspace_retrieval.py`, `src/agentic_rag/workspace_agent.py`):** Strip explicitly named filenames (with extensions) from retrieval queries and exclude extension/filename tokens from inflating body relevance, eliminating false answers on unanswerable file-scoped queries (`ts-05`, `cl-07`) while keeping cross-document queries intact.
3. **Contradiction precision (`src/agentic_rag/workspace_agent.py`):** Exclude filename tokens and generic glue words when matching conflicts against question terms so unrelated clauses (e.g., cure period vs. auto-renewal notice) no longer trigger spurious discrepancies.
4. **Excerpt integrity (`src/agentic_rag/workspace_agent.py`):** Stop classifying numbered clause lead-ins containing a mid-line period as headings, keep short clause labels (`9.2 Venue.`) attached to their body sentence, raise the excerpt cap to 760 chars, and preserve short injection-free sections (such as compact Markdown tables) intact.
5. **Label corrections (`data/evaluation/multi_domain/questions.jsonl`):** Updated `cl-05` expected CSV `row_start` from `14` to physical line `17` (accounting for the header and two blank spacer rows) and allowed optional Markdown backticks in `ts-01` (`zstd` level `3`) and `ts-04` (`MQTT 5.0`).

### Limits

These 36 cases exercise deterministic parsing, FTS5 search, `Decimal` math, contradiction logic, prompt-injection stripping, and scope isolation on synthetic fixtures. They do not measure open-ended LLM phrasing, OCR quality on scanned PDFs, or performance on large real-world enterprise collections.

### Reproduction

```sh
uv run --no-sync python scripts/generate_multi_domain_eval.py
uv run --no-sync python scripts/evaluate_multi_domain.py --output /tmp/multi-domain-eval.json
```
