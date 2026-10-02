# Project 1.2: Filing KPI Extraction & Q&A Service — LangChain on AWS
## Specification Document (FDE Engagement Format)

**Version:** 1.0
**Date:** October 2026
**Builds on:** Project 1 (`project1-earnings-rag/`): EDGAR fetch, hybrid retrieval SQL, measured relevance gate, citation verification, eval harness
**Stack:** LangChain (LCEL, `langchain-core`) · Amazon Bedrock (Claude) via `langchain-aws` · Amazon RDS for PostgreSQL + pgvector · HuggingFace embeddings/reranker · FastAPI on ECS Fargate · EventBridge Scheduler · Terraform
**Sibling project:** [Project 1.1 — LangGraph research agent](project1.1-langgraph-agent-spec.md)

---

## 0. How to Read This Spec

This spec is scoped the way a Forward Deployed Engineer scopes work at a client site. Section 2 records what the client actually needs. Every design choice after that points back to it.

The client is **fictional**. It's realistic enough to produce the materials an FDE actually delivers: discovery notes, a KPI definition sign-off, success criteria, infrastructure in the client's cloud account, a demo and a handoff.

**The core lesson of 1.2 is the opposite of 1.1.** Project 1.1 needed loops, pauses and memory, so it used LangGraph. Project 1.2's flows are **straight lines**: fetch → extract → store, and question → retrieve → answer. A straight line doesn't need a graph or an agent. LangChain earns its place here for other reasons: **provider portability, standard interfaces, batching/retry/fallback built in, and a client team that already knows it.**

---

## 1. Engagement Brief

| | |
|---|---|
| **Client** | Harbor Ridge Asset Management (fictional), a $9B fundamental equity manager |
| **Users** | 12 analysts (consumers of the KPI table), 4 PMs (Q&A users), and a 2-person internal data engineering team (future owners) |
| **Executive sponsor** | CTO |
| **Status at start** | Analysts copy KPIs from 10-Qs and 10-Ks into Excel models by hand: about 40 names × 8 KPIs × 4 quarters. They saw a demo of Project 1 and want "that, but filling our models". |
| **Engagement length** | 2 weeks on site + 1 week of remote support |
| **Deployment target** | The **client's AWS account**: private VPC, existing RDS PostgreSQL instance, ECS cluster. All LLM access goes through **Amazon Bedrock**. |

---

## 2. Discovery Findings

These came from a 1-hour workshop with 4 analysts, a review of 3 live Excel models, a security call with the CTO's team, and a code walkthrough with the data engineering team.

### 2.1 Needs (with evidence)

| # | Need | Evidence | Who |
|---|------|----------|-----|
| N1 | **Fill KPIs automatically** when a new filing lands, with a link back to the source sentence | ~6 analyst-hours per earnings season per analyst spent copying numbers; 2 copy errors found in last quarter's models | Analysts |
| N2 | **Every number must be traceable.** "If I can't click through to the sentence, I can't use it." | Model review practice: the PM spot-checks 5 numbers per model | Analysts, PMs |
| N3 | **Never invent a number.** Blank is acceptable; wrong is not. | A previous vendor tool filled missing segment revenue with a plausible-looking figure, and trust collapsed | CTO |
| N4 | **Simple Q&A over the same filings** for PMs ("What did NVDA say about export restrictions?"). No multi-step research needed. | PM interviews | PMs |
| N5 | **The internal team must own it after handoff** and be able to add a KPI without the FDE | 2 engineers, strong Python, **already use LangChain** for an internal doc-search tool | CTO |

### 2.2 Constraints

- **Data stays in the client's AWS account.** LLM calls go **only** through Amazon Bedrock over a **VPC interface endpoint** (PrivateLink). No direct Anthropic or OpenAI API calls, and no SaaS tracing.
- **Infrastructure as code is mandatory.** The client uses **Terraform**, so nothing gets created by hand in the console.
- **Bedrock model access** must be requested per model per region. The client said approval takes about 3 business days. **Request on Day 1.**
- **Bedrock quotas:** the default tokens-per-minute is low enough to throttle a 40-filing batch, so the design has to be throttle-aware.
- **Least privilege:** the IAM role may invoke **only** the specific approved model IDs.

### 2.3 Discovery questions to ask (and answers received)

| Question | Answer | Design impact |
|----------|--------|---------------|
| What *exactly* is "gross margin" in your models: GAAP or non-GAAP? Percent or dollars? | GAAP, percent, one decimal place. Non-GAAP is a **separate** KPI. | A **KPI catalog** with definitions, signed off by analysts (5.3). The LLM must not choose a definition. |
| Which filings? | 10-Q and 10-K only. 8-Ks are out of scope. | Smaller ingestion surface |
| How fast after the filing? | Same day is fine, before market open the next day. | A **daily batch** is enough. No streaming or event-driven ingestion. |
| What happens when a KPI isn't in the filing? | Leave it blank and say "not reported". | An explicit `not_found` status in the schema (N3) |
| Where do analysts consume it? | Excel, via their existing ODBC connection to Postgres. | Output is a **Postgres view**, not a new UI |
| Who gets told when the batch fails? | The data engineering on-call channel. | SNS → their existing alerting |

---

## 3. Why LangChain (and Why Not an Agent)

### 3.1 Requirement → feature map

| Need / constraint | What the system must do | LangChain feature | Without it |
|-------------------|-------------------------|-------------------|------------|
| Bedrock-only (2.2) | Call Claude through Bedrock today, and possibly switch provider later without a rewrite | **`init_chat_model` / `ChatBedrockConverse`**, one interface for every provider | Rewrite every call site when the provider changes |
| N1, N3 | Get typed, validated output from every LLM call | **`.with_structured_output(PydanticModel)`** | Hand-built tool schemas + parsing (what Project 1 does today) |
| Bedrock throttling (2.2) | Run 40 filings × 8 KPIs concurrently without hitting quotas | **`.batch(..., config={"max_concurrency": n})`** + **`.with_retry()`** | A hand-written semaphore + backoff |
| Availability | Survive a regional Bedrock problem | **`.with_fallbacks([...])`** (e.g. a secondary model or region) | try/except chains |
| N5 | A small team must read, extend and own the code | **LCEL**: one composition style (`prompt \| model \| parser`) the team already uses | A custom framework they would have to learn |
| No SaaS tracing (2.2) | Capture tokens, latency and cost per call | **Callbacks** (`BaseCallbackHandler`) writing to Postgres/CloudWatch | Instrumenting every function by hand |

### 3.2 Why NOT LangGraph or an agent here

- **The KPI flow is fixed:** for each KPI in the catalog, retrieve, extract, verify, store. The LLM never decides *what to do next*, only *what the number is*. An agent would add cost, latency and **variance**, and variance is exactly what N3 forbids.
- **No pause/resume, no conversation memory, no loops.** None of LangGraph's reasons to exist (see Project 1.1, Section 3) apply here.
- **Interview line:** *"I use the least machinery that solves the problem. The client's flow was a straight line, so I used LCEL chains, not a graph and not an agent."*

### 3.3 Use LangChain's *interfaces*, keep proven *implementations*

Project 1's hybrid retrieval SQL (vector + Postgres FTS + RRF) and its measured relevance gate (rerank score > **-3.0**) are already validated. LangChain's stock `PGVector` store is **dense-only** and uses its own tables. Replacing working hybrid search with weaker dense-only search to "use the framework" would be a regression.

**Decision:** wrap the existing code behind LangChain interfaces (`BaseRetriever`, `BaseDocumentCompressor`). The rest of the chain composes with them like any built-in component. Section 9 still runs an A/B against the stock `PGVector` retriever, so the decision is **measured, not assumed**.

---

## 4. Success Criteria (signed off by the CTO on Day 2)

| Metric | Target | Measured by |
|--------|--------|-------------|
| KPI **value accuracy** (exact match after unit normalization) | **≥ 95%** | 80-value hand-labelled set (9.2) |
| **False-fill rate** (value returned when the truth is "not reported") | **≤ 1%** (N3) | Labelled set, `not_found` cases |
| KPI **citation verified** (quote found verbatim in the cited chunk) | **≥ 98%** | Automatic, every run |
| **XBRL reconciliation** agreement (where XBRL has the fact) | **≥ 97%**, with every disagreement flagged for review | 5.5 |
| Q&A citation precision | **≥ 96%** (Project 1 parity) | Existing golden set |
| Q&A p95 latency | **< 4 s** (Bedrock adds overhead vs. the direct API) | Golden set |
| Daily batch completes | **100%** of new coverage-list filings by 06:00 ET | CloudWatch + `extraction_runs` |
| Cost per filing (8 KPIs) | **≤ $0.25** | Callback cost tracking |
| **Handoff test** | The client team adds a new KPI end to end **without FDE help** | Day 10 pairing session |

---

## 5. Architecture

### 5.1 System overview

```
          EventBridge Scheduler (daily 18:30 ET)
                        │
                        ▼
   ┌──────────────────────────────────────────── ECS Fargate task: batch ───┐
   │ 1. poll EDGAR for coverage list ──► new filings?                       │
   │ 2. ingest  (existing fetch/parse; LangChain splitter → Documents)      │
   │ 3. embed + store (existing schema in RDS pgvector)                     │
   │ 4. KPI extraction chain  .batch(filings × catalog, max_concurrency=4)  │
   │ 5. XBRL reconciliation (SEC companyfacts)                              │
   │ 6. upsert kpi_values  →  summary to SNS                                │
   └────────────────────────────────────────────────────────────────────────┘
                        │                         ▲
                        ▼                         │ Bedrock (VPC endpoint)
   RDS PostgreSQL + pgvector (private subnets)    │
     document_chunks · filings · kpi_values       │
     extraction_runs · query_logs                 │
     VIEW analyst_kpis  ◄── Excel via ODBC        │
                        ▲                         │
   ┌────────────────────┴──── ECS Fargate service: api (internal ALB) ──────┐
   │ POST /ask        → Q&A chain                                           │
   │ GET  /kpis       → read kpi_values                                     │
   │ POST /extract/{filing_id} → re-run one filing (manual fix-up)          │
   └────────────────────────────────────────────────────────────────────────┘
```

### 5.2 Shared building blocks (LangChain interfaces over existing code)

```python
# src/lc/retriever.py
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

class HybridPgRetriever(BaseRetriever):
    """Project 1's vector + FTS + RRF search, exposed as a LangChain retriever."""
    pool: object                    # psycopg_pool.ConnectionPool
    ticker: str | None = None
    filing_id: int | None = None    # KPI extraction searches ONE filing
    k: int = 20

    def _get_relevant_documents(self, query, *, run_manager):
        with self.pool.connection() as conn:
            rows = hybrid.hybrid_search(conn, query, ticker=self.ticker,
                                        filing_id=self.filing_id, limit=self.k)
        return [Document(page_content=r["chunk_text"],
                         metadata={k: v for k, v in r.items() if k != "chunk_text"})
                for r in rows]
```

```python
# src/lc/compressor.py
class GatedCrossEncoderReranker(BaseDocumentCompressor):
    """Rerank with the cross-encoder, KEEP the score in metadata, and drop anything
    at or below the measured gate. The stock CrossEncoderReranker doesn't expose
    scores, and the gate needs them."""
    top_n: int = 5
    min_score: float = -3.0         # measured in Project 1. Re-derive if the models change.
    ...
```

```python
retriever = ContextualCompressionRetriever(
    base_compressor=GatedCrossEncoderReranker(),
    base_retriever=HybridPgRetriever(pool=pool),
)
```

**Small change to existing code:** `hybrid_search()` gets an optional `filing_id` filter, so extraction searches only the filing being processed.

**Chunking:** the ingestion step swaps the word-count chunker for `RecursiveCharacterTextSplitter.from_huggingface_tokenizer(...)` using the **embedding model's own tokenizer**, so chunk sizes are measured in the units the model actually sees. Re-run the Q&A eval after the swap, because a chunking change counts as a retrieval change.

### 5.3 KPI catalog (the contract with the analysts)

`config/kpi_catalog.yaml`. This is **data, not code**, so adding a KPI is a config change plus a labelled example (N5).

```yaml
version: 3
kpis:
  - id: revenue_total
    label: Total revenue
    basis: GAAP
    unit: USD_millions
    period: reported_quarter          # or fiscal_year for 10-K
    search_queries:                   # retrieval hints, several phrasings
      - "total net revenue for the quarter"
      - "net sales total"
    definition: >
      Total consolidated revenue (net sales) for the reporting period as stated in the
      income statement or MD&A. Not segment revenue. Not guidance.
    xbrl_concepts: [us-gaap:Revenues, us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax]

  - id: gross_margin_pct
    label: Gross margin %
    basis: GAAP
    unit: percent_1dp
    definition: >
      GAAP gross margin as a percentage of revenue, as stated by the company.
      If only gross profit and revenue are given, return not_found. Do NOT compute it.
    xbrl_concepts: []                 # no direct XBRL fact; reconciliation skipped

  # operating_income, eps_diluted, opex_total, cash_and_equivalents,
  # forward_guidance_revenue (text + range), share_repurchase_amount
```

**The "do NOT compute" rule** comes from Project 1's system prompt rule 4 and from N3. Derived numbers are where plausible-looking errors come from. Analysts compute ratios in their own models.

### 5.4 KPI extraction chain (LCEL)

```python
class KPIValue(BaseModel):
    kpi_id: str
    status: Literal["found", "not_found"]
    value: float | None = None
    unit: str | None = None
    period_label: str | None = None        # as written, e.g. "three months ended June 28, 2026"
    chunk_id: int | None = None
    quote: str | None = None               # VERBATIM sentence containing the number
    # filled by OUR code, never the model:
    verified: bool = False
    xbrl_value: float | None = None
    xbrl_match: bool | None = None

extract_prompt = ChatPromptTemplate.from_messages([
    ("system", EXTRACTION_SYSTEM),        # Project 1 rules + "return not_found if absent"
    ("human", "KPI definition:\n{definition}\n\nPassages:\n{context}\n\nExtract {label}."),
])

llm = (ChatBedrockConverse(model=BEDROCK_MODEL_ID, temperature=0)
       .with_retry(stop_after_attempt=4, wait_exponential_jitter=True)
       .with_fallbacks([ChatBedrockConverse(model=BEDROCK_FALLBACK_MODEL_ID, temperature=0)]))

retrieve_for_kpi = RunnableLambda(lambda x: retriever_for(x["filing_id"])
                                  .invoke(" | ".join(x["search_queries"])))

kpi_chain = (
    RunnablePassthrough.assign(docs=retrieve_for_kpi)
    | RunnableBranch(
        (lambda x: not x["docs"], RunnableLambda(not_found)),     # relevance gate → no LLM call
        RunnablePassthrough.assign(context=lambda x: format_passages(x["docs"]))
        | RunnablePassthrough.assign(kpi=extract_prompt | llm.with_structured_output(KPIValue))
        | RunnableLambda(verify_quote)        # reuse Project 1 verify logic on the quote
        | RunnableLambda(normalize_units)     # "$1.2 billion" → 1200.0 USD_millions
    )
)

# One filing = 8 KPIs; one batch run = all new filings × all KPIs.
results = kpi_chain.batch(inputs, config={"max_concurrency": settings.MAX_CONCURRENCY,
                                          "callbacks": [PgCostCallback(run_id)]},
                          return_exceptions=True)
```

**Guardrails carried over from Project 1 and added for N3:**
1. **Relevance gate before the LLM:** no chunk above -3.0 means `not_found`, with no tokens spent.
2. **Structured output:** the model can only return a `KPIValue`.
3. **Verbatim quote check:** the quote must appear in the cited chunk, **and** the numeric value must appear in the quote. A number that isn't in its own quote is the clearest sign of a hallucination.
4. **No computation:** a system prompt rule plus a check that `value` appears verbatim in the quote.
5. **Injection defense:** passages wrapped in `<passage>` tags and declared to be data (same as Project 1).
6. **`return_exceptions=True`:** one bad filing must not fail the whole batch. Each failure is stored as an error row and alerted on.

### 5.5 XBRL reconciliation (independent check)

SEC publishes structured XBRL facts per company (`https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`). For every KPI with `xbrl_concepts`, look up the fact for the same period:

| Outcome | Action |
|---------|--------|
| LLM value == XBRL value (within rounding) | `xbrl_match=true`, confidence high |
| Mismatch | `xbrl_match=false`. **Show both** in the analyst view, flagged for review. Never auto-overwrite. |
| No XBRL fact | Skip. Rely on quote verification. |

**Why this matters for the FDE story:** it's an independent ground truth that costs nothing. It catches extraction errors the LLM can't catch itself, and it gives the CTO a number they can trust without hand-labelling every quarter.

### 5.6 Q&A chain (N4)

Single-pass RAG: **the same retriever and the same answer schema as Project 1**, rebuilt in LCEL.

```python
qa_chain = (
    RunnablePassthrough.assign(docs=itemgetter("question") | retriever)
    | RunnableBranch(
        (lambda x: not x["docs"], RunnableLambda(refuse)),         # same refusal message
        RunnablePassthrough.assign(context=lambda x: format_passages(x["docs"]))
        | RunnablePassthrough.assign(raw=qa_prompt | llm.with_structured_output(Answer))
        | RunnableLambda(verify_and_downgrade)   # existing verify_citations + confidence downgrade
    )
)
```

Same system prompt rules as Project 1: data-not-instructions, no investment advice, verbatim quotes, cite every claim.

### 5.7 Data model additions (`db/migrations/003_kpis.sql`)

- `kpi_values`: `filing_id, ticker, kpi_id, status, value, unit, period_label, chunk_id, quote, verified, xbrl_value, xbrl_match, catalog_version, prompt_version, model_id, run_id, extracted_at`. **Unique `(filing_id, kpi_id)`, upsert on re-run**, so re-running is idempotent.
- `extraction_runs`: `run_id, started_at, finished_at, filings_seen, filings_new, kpis_found, kpis_not_found, errors, cost_usd`.
- `VIEW analyst_kpis`: one row per ticker × period × KPI with a source link (EDGAR URL + quote), and `needs_review = NOT verified OR xbrl_match = false`.
- Every value records `catalog_version`, `prompt_version` and `model_id`. When a number is questioned in six months, you can say exactly which prompt and model produced it.

---

## 6. AWS Deployment (Client Account, Terraform)

| Component | Resource | Notes |
|-----------|----------|-------|
| Network | Existing VPC, private subnets | The FDE doesn't create VPCs and asks the client's platform team |
| Bedrock access | **VPC interface endpoint** `bedrock-runtime` | Keeps LLM traffic private (2.2) |
| Database | Existing **RDS PostgreSQL** + `CREATE EXTENSION vector` | pgvector is supported on RDS. Check the engine version on Day 1. |
| Batch | **ECS Fargate task** + **EventBridge Scheduler** (daily) | Not Lambda: the PyTorch + sentence-transformers image is too large and too slow to cold start |
| API | **ECS Fargate service** behind an **internal ALB** | Not internet-facing |
| Images | ECR, one image, two entrypoints (`batch`, `api`) | |
| Secrets | **Secrets Manager** (DB creds, SEC user agent) | Nothing in env files in AWS |
| IAM | Task role: `bedrock:InvokeModel` on **specific model ARNs only**, plus Secrets Manager read, plus SNS publish | Least privilege (2.2) |
| Egress | NAT for `sec.gov` only (security-group / firewall allowlist) | EDGAR fetch + XBRL |
| Alerts | SNS topic → client's on-call | Batch failure, error rate > 5%, XBRL mismatch spike |
| Logs/metrics | CloudWatch Logs + custom metrics from the callback handler | |

**Local dev parity:** the same code runs locally against Docker Postgres with `LLM_PROVIDER=anthropic`, through the same `init_chat_model` switch. Only config changes between laptop and AWS. That's the provider-portability requirement in action.

---

## 7. Observability

- **`PgCostCallback(BaseCallbackHandler)`:** `on_llm_end` reads token usage from the response metadata, computes cost with the existing `estimate_cost()` (with Bedrock prices added to the table), and writes to `query_logs` (Q&A) or `extraction_runs` (batch).
- **CloudWatch custom metrics:** `kpis_extracted`, `kpis_not_found`, `verify_fail_rate`, `xbrl_mismatch_rate`, `throttle_retries`, `cost_usd`.
- **Dashboard:** one CloudWatch dashboard defined in Terraform and handed over with the code.
- **Tracing:** no LangSmith (2.2). The callbacks are the documented hook if the client later approves a tracer.

---

## 8. Configuration

| Setting | Default | Why it's a dial |
|---------|---------|-----------------|
| `LLM_PROVIDER` | `bedrock` | `anthropic` for local dev |
| `BEDROCK_MODEL_ID` / `BEDROCK_FALLBACK_MODEL_ID` | per client approval | Exact IDs depend on region and inference profile. Confirm on Day 1. |
| `MAX_CONCURRENCY` | 4 | Tune to the Bedrock quota the client actually has |
| `MIN_RERANK_SCORE` | -3.0 | Measured. Re-derive if the embedding model or reranker changes. |
| `KPI_CATALOG_PATH` | `config/kpi_catalog.yaml` | Owned by analysts + data engineering |
| `XBRL_TOLERANCE_PCT` | 0.5 | Rounding differences between filings and XBRL |

---

## 9. Evaluation & Testing

### 9.1 Q&A parity (LangChain vs Project 1)

Run the existing golden set through `answer_question()` (Project 1) and through `qa_chain`. Pass if the LangChain version is **within 2 points** on answer/refuse accuracy and citation precision, and within the latency target. **Migrating frameworks must not make answers worse.** Prove it before building anything new.

### 9.2 KPI labelled set

- **10 filings × 8 KPIs = 80 values**, hand-labelled by the FDE and **checked by one analyst** (1 hour of their time, booked during discovery).
- Include **at least 10 true `not_found` cases** (e.g. a company that doesn't report gross margin %). These are the cases that measure N3.
- Store in `eval/kpi_labels.json` with value, unit, period and the source sentence.

`python -m eval.run_kpi_eval` reports value accuracy, false-fill rate, citation verified %, XBRL agreement, cost per filing, and a **pass/fail gate** against Section 4. This is the same pattern as Project 1's `run_eval.py`.

### 9.3 Retriever A/B (the "measure, don't assume" check from 3.3)

Same labelled set, two retrievers:
- `HybridPgRetriever` + gated reranker (proposed)
- Stock `PGVector` dense-only + `CrossEncoderReranker`

Report KPI accuracy and recall@5 for both. Keep the winner, and write the result into the ADR either way.

### 9.4 Tests (`pytest`)

- `normalize_units`: "$1.2 billion", "1,234 million", "(123)" negatives, "12.3%".
- `verify_quote`: number-in-quote check, whitespace and case normalization.
- Chain tests with a **fake chat model** (`langchain_core` fake models) returning canned `KPIValue`s. No Bedrock calls in CI.
- Idempotency: running the same filing twice produces the same `kpi_values` row count.
- Batch resilience: one filing raises an exception, and the other filings still complete. The error is recorded.

---

## 10. Delivery Plan (10 working days)

| Days | Milestone | Deliverable | Demo moment |
|------|-----------|-------------|-------------|
| 1 | **Kickoff** | **Request Bedrock model access + quota increase** (long lead time), AWS access, RDS pgvector check, KPI workshop booked | — |
| 2 | **Discovery sign-off** | KPI catalog v1 signed by analysts; success criteria signed by the CTO; 80-value labelled set started | "Here's exactly what 'gross margin' means in your models" |
| 3–4 | **M1: Q&A parity** | `HybridPgRetriever`, gated reranker, `qa_chain`, parity eval passes (local, Anthropic API) | Same answers, now on LangChain interfaces |
| 5–6 | **M2: Extraction** | `kpi_chain`, unit normalization, quote + number verification, labelled-set eval, retriever A/B | 8 KPIs from one NVDA 10-Q with click-through quotes |
| 7 | **M3: Batch + XBRL** | EDGAR polling, `.batch()` with concurrency/retry/fallback, idempotent upserts, XBRL reconciliation, `analyst_kpis` view | Analyst opens Excel and sees the numbers appear |
| 8–9 | **M4: AWS** | Terraform: ECS task + service, Scheduler, Bedrock endpoint, IAM, Secrets, SNS, dashboard. First scheduled run in the client account. | Overnight run completes; SNS summary in their channel |
| 10 | **M5: Handoff** | Runbook, ADR, eval report. **Pairing session: the client team adds a KPI** (`capex_total`) to the catalog plus 5 labels, runs the eval, and deploys. | They ship a KPI; the FDE only watches |
| +1 wk | Remote support | First real earnings-season run; tune concurrency and the catalog | — |

---

## 11. Demo Script (Final Readout, 20 minutes)

1. **Before (2 min):** an analyst's Excel model with hand-copied numbers and the 2 copy errors from last quarter.
2. **The overnight run (4 min):** CloudWatch dashboard and SNS summary: "38 filings, 304 KPIs, 281 found, 23 not reported, 0 errors, $7.10".
3. **Trust (5 min):** open `analyst_kpis` in Excel and click a number. Show the EDGAR link, the exact sentence, ✓ quote verified, ✓ XBRL match. Then show a **flagged** row (XBRL mismatch) and explain why it's flagged rather than silently "fixed".
4. **The N3 promise (3 min):** a KPI the company doesn't report shows **not reported**, not a guess. Show the false-fill rate from the eval: 0 of 12.
5. **Q&A (3 min):** a PM asks about export restrictions and gets a cited answer. Then "Should we buy NVDA?" gets the refusal.
6. **Ownership (3 min):** replay how their engineer added `capex_total` on Day 10.

---

## 12. Handoff Package

| Artifact | Contents |
|----------|----------|
| `docs/ADR-002-langchain-not-agent.md` | Why LCEL and not LangGraph or an agent; why custom retriever over stock `PGVector` (with the A/B numbers); why Bedrock via `langchain-aws` |
| `docs/RUNBOOK.md` | Re-run one filing; backfill a quarter; handle throttling (lower `MAX_CONCURRENCY`, request quota); rotate secrets; respond to an XBRL-mismatch spike; upgrade LangChain safely |
| `docs/ADDING_A_KPI.md` | Step by step: catalog entry → 5 labels → run eval → PR → deploy. **Validated by the client team on Day 10.** |
| `terraform/` | All infrastructure, with a README per module |
| Eval report | Q&A parity, KPI metrics, retriever A/B, known failure cases |

---

## 13. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Bedrock model access or quota delayed | High | High (blocks M4) | Request on Day 1; build M1–M3 locally on the Anthropic API through the same `init_chat_model` switch |
| Throttling during earnings season (many filings at once) | High | Med | `max_concurrency` + `with_retry` + `with_fallbacks`; the batch tolerates partial failure and re-runs only the failures |
| Financial tables broken by text chunking (numbers lose their row/column labels) | High | High | Table-to-text conversion at parse time ("Revenue, Q2 2026: 46,743"), per the original spec §3.2; XBRL reconciliation catches what slips through |
| KPI definition drift (analysts disagree on "gross margin") | Med | High | Catalog with `basis` + `definition`, signed off and versioned; `catalog_version` on every row |
| LangChain package churn (the 1.x reorganization moved legacy chains and retrievers into `langchain-classic`) | Med | Low | Depend mainly on `langchain-core` interfaces; pin exact versions; verify import paths at pin time; upgrades are a runbook task |
| Silent quality regression after a model or prompt change | Med | High | `prompt_version` + `model_id` on every row; the KPI eval gate runs in CI before deploy |
| Analysts treat flagged values as correct | Med | Med | `needs_review` column is highlighted in the view; summary counts flagged values in the SNS message |

---

## 14. Out of Scope

- **Agents, tool selection, multi-step research.** That's Project 1.1.
- **8-K material event detection.** The client deferred it.
- **Computed ratios** (margins derived from line items). Analysts compute them in Excel. Deliberately excluded (N3).
- **A new UI.** Excel via ODBC is the interface (2.3).
- **Fine-tuning a model on Bedrock.** Revisit only if the eval shows a systematic gap that prompting and retrieval can't close.
- **Non-US filings** (20-F/6-K).

---

## 15. FDE Interview Talking Points

- *"Why LangChain and not LangGraph?"* The flow was a straight line. I use the least machinery that solves the problem. LangChain bought provider portability for a Bedrock-only client, batching/retry/fallback for quota limits, and a codebase the client's team already knew how to maintain.
- *"Did you just use the framework's defaults?"* No. Its standard vector store was dense-only and would have been a regression. I wrapped our proven hybrid search in its `BaseRetriever` interface and A/B tested it against the stock store to justify that.
- *"How did you stop hallucinated numbers?"* A relevance gate before the LLM, structured output with an explicit `not_found`, a verbatim quote check, a check that the number appears in its own quote, a no-computation rule, and an independent XBRL reconciliation. I measured the false-fill rate directly.
- *"What was the hardest part?"* Not the code. It was getting 4 analysts to agree on what "gross margin" means, and making that definition data instead of a prompt hidden in code.
- *"How do you know the handoff worked?"* Their engineer shipped a new KPI to production on Day 10 while I watched.

---

*End of Specification Document*
