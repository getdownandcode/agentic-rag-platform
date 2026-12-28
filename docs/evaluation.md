# Evaluation of the Microsoft 10-K RAG pipeline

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

## Release scope

The public demo uses eight original filing summaries plus two audited annual financial rows, with links to the actual PDF pages. The full-corpus experiment uses the separate Qdrant index described above. Open-domain factual accuracy and abstention are the remaining quality limitations. This experiment does not establish production readiness for unattended financial decisions or broader enterprise corpora.
