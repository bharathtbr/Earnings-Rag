# Project 1: Production RAG — Earnings Intelligence Platform
## Specification Document

**Version:** 1.0
**Date:** March 2026
**Stack:** pgvector (PostgreSQL) · HuggingFace Models · FastAPI · LangChain/LangGraph

---

## 1. Problem Statement

Equity analysts and portfolio managers at hedge funds manually read 500+ earnings transcripts, 10-K and 10-Q filings per quarter. Each analyst spends approximately 20 hours per quarter on this work. The problems this creates:

- **Signal latency:** Insights from earnings calls arrive days after publication
- **Coverage gaps:** Analysts can only cover a limited number of companies deeply
- **Inconsistency:** Different analysts extract metrics differently, creating noise
- **Cross-company blindness:** Identifying sector-wide patterns (e.g., all semis guiding margins lower) is nearly impossible manually
- **Hidden risk:** Material disclosures buried in MD&A sections go unread

**Goal:** Build a production RAG system that allows analysts to query across 500+ company filings in natural language, returning structured, cited answers in under 3 seconds at $0.03/query.

---

## 2. System Overview

The system consists of five layers:

```
Data Ingestion Layer        → SEC EDGAR API → Document chunking → Embeddings → pgvector
Retrieval Layer             → Hybrid search (vector + PostgreSQL FTS)
Agentic Orchestration Layer → ReAct agent → Query decomposition → Self-correction
Extraction & Generation     → Fine-tuned HuggingFace model → Pydantic structured output
Serving & Observability     → FastAPI → Langfuse tracing → RAGAS evaluation
```

Each layer is independently deployable and testable.

---

## 3. Data Architecture

### 3.1 Document Sources

| Source | Format | Fetch Method | Frequency |
|--------|--------|-------------|-----------|
| SEC EDGAR 10-K | PDF / HTML | EDGAR Full-Text API | Quarterly |
| SEC EDGAR 10-Q | PDF / HTML | EDGAR Full-Text API | Quarterly |
| Earnings Call Transcripts | Text / PDF | EDGAR + broker feeds | Quarterly |
| 8-K Filings (material events) | HTML | EDGAR RSS feed | Daily |

### 3.2 Document Processing Pipeline

**Step 1 — Fetch**
- Pull filings from SEC EDGAR API for a defined ticker universe (start: 50 tickers, scale to 500)
- Store raw files in object storage (S3 or local filesystem) with metadata: ticker, filing_type, filing_date, fiscal_quarter

**Step 2 — Parse**
- Extract plain text from PDF/HTML using document parser (PyMuPDF or Unstructured.io)
- Preserve structure: section headers, tables, page numbers
- Tables require special handling — convert to row-per-metric text format for embedding

**Step 3 — Chunk**
- Strategy: **semantic chunking** (not fixed-size) — chunk at paragraph and section boundaries
- Chunk size: 400–600 tokens with 100-token overlap
- Each chunk carries metadata: ticker, filing_type, filing_date, section_name, page_number, chunk_id

**Step 4 — Embed**
- Use fine-tuned HuggingFace embedding model (see Section 5)
- Generate 768-dimensional dense vector per chunk
- Also generate PostgreSQL `tsvector` representation per chunk for sparse retrieval

**Step 5 — Store**
- Insert into pgvector table: vector + full text + metadata
- Index: HNSW index on vector column for fast ANN search
- Index: GIN index on `tsvector` column for fast full-text search

### 3.3 pgvector Schema Design

**Core tables:**

- `companies` — ticker, name, sector, industry, market_cap_tier
- `filings` — filing_id, ticker, filing_type, filing_date, fiscal_quarter, fiscal_year, raw_file_path
- `document_chunks` — chunk_id, filing_id, chunk_text, section_name, page_number, token_count, embedding (vector), fts_vector (tsvector)
- `query_logs` — query_id, query_text, retrieved_chunks, generated_answer, latency_ms, cost_usd, ragas_score, created_at

**Key design decisions:**
- Store embedding and full text in same row — eliminates join latency at query time
- `tsvector` column computed and stored at ingestion — no runtime conversion overhead
- HNSW index (not IVFFlat) — better recall at query time, slower build, acceptable for 50K–200K chunks
- Partition `document_chunks` by filing_type — enables targeted retrieval (only search transcripts, or only 10-Ks)

---

## 4. Retrieval Architecture

### 4.1 Hybrid Retrieval

Single SQL query combining both retrieval methods:

**Vector search component:** Finds semantically similar chunks using cosine distance on the embedding column. Captures meaning even when exact terms differ (e.g., "margin compression" matches "gross profit decline").

**Full-text search component:** PostgreSQL `tsvector` + `tsquery` with BM25-style ranking via `ts_rank`. Captures exact financial terms, ticker symbols, specific metric names (e.g., "EPS", "free cash flow", "capex guidance").

**Merge strategy — Reciprocal Rank Fusion (RRF):**
- Both searches return top-50 results each
- RRF combines rankings: `score = 1/(k + rank_vector) + 1/(k + rank_fts)` where k=60
- Output: top-20 chunks by combined RRF score

**Metadata filtering applied before retrieval:**
- Date range filter: Only search filings within specified fiscal quarters
- Sector filter: Narrow to specific GICS sector if query is sector-specific
- Filing type filter: Separate transcript search from 10-K/10-Q search

### 4.2 Reranking

- Pass top-20 hybrid results through a cross-encoder reranker
- Cross-encoder: `cross-encoder/ms-marco-MiniLM-L-6-v2` as base, fine-tuned on financial query-passage pairs
- Cross-encoder scores each (query, chunk) pair directly — more accurate than embedding cosine similarity
- Output: top-5 reranked chunks passed to LLM

**Why reranking matters:** Vector search optimizes for embedding space proximity, not answer relevance. A chunk about "margin" in a risk disclosure section may be semantically close but not answer a guidance question. The cross-encoder fixes this.

### 4.3 Query-Time Enrichment

Before retrieval, apply query expansion:
- **Ticker normalization:** "Apple" → "AAPL", "Nvidia" → "NVDA"
- **Metric synonym expansion:** "margins" → ["gross margin", "operating margin", "gross profit"]
- **Temporal anchoring:** "last quarter" → resolved to specific fiscal quarter based on current date
- **Sector mapping:** "semiconductors" → GICS sub-industry list for filter injection

---

## 5. HuggingFace Model Strategy

Two separate models — one for retrieval, one for generation.

### 5.1 Embedding Model (Retrieval)

**Base model:** `BAAI/bge-large-en-v1.5` (1024-dim, strong general retrieval)

**Why this base:** Best-in-class on MTEB retrieval benchmarks, particularly on long-document retrieval tasks. Outperforms OpenAI text-embedding-3-large on domain-specific tasks after fine-tuning.

**Fine-tuning approach:**
- Task: Contrastive learning (bi-encoder training)
- Training data format: triplets of (query, positive_passage, negative_passage)
- Positives: Analyst query paired with the exact chunk that answers it (from human-labeled ground truth)
- Hard negatives: Chunks from same filing that don't answer the query (same company, same filing, wrong section)
- Training framework: `sentence-transformers` library with MultipleNegativesRankingLoss
- Training size: 2,000–5,000 triplets to start (100 analyst queries × 20–50 positive/negative pairs each)
- Output dimension: Reduce to 768 dimensions via linear projection layer to keep pgvector storage manageable

**Training data creation:**
- Start with 100 manually labeled (query, passage) pairs from analyst feedback
- Bootstrap additional pairs using GPT-4 to generate synthetic queries from known-good passages
- Validate synthetic pairs with analysts before including in training

**When to fine-tune:** After building the baseline system with the off-the-shelf model first. Measure retrieval precision@5 on a validation set. If below 80%, fine-tuning is warranted. Expected gain: 5–15% precision improvement on financial queries.

### 5.2 Generation / Extraction Model

**Base model:** `mistralai/Mistral-7B-Instruct-v0.2`

**Why this base:** Strong instruction following, fits in 16GB VRAM with 4-bit quantization, good at structured JSON output, permissive license.

**Fine-tuning approach:**
- Task: Structured metric extraction from earnings text
- Training data format: Instruction-response pairs
  - Input: System instruction + raw earnings transcript chunk
  - Output: JSON with extracted metrics (EPS, revenue, guidance values, YoY changes, citations)
- Method: QLoRA (4-bit quantization + LoRA adapters on q_proj, v_proj, k_proj, o_proj)
- Training size: 2,000 (transcript chunk, structured JSON) pairs
- Framework: HuggingFace TRL `SFTTrainer`
- Hardware: 1× A100 (or RTX 4090), ~3–4 hours training time

**DPO alignment (Phase 2):**
- After SFT, apply DPO to improve extraction reliability
- Preference pairs: Good extractions (precise values, correct citations) vs. bad extractions (hallucinated values, wrong citations)
- 500 preference pairs sufficient
- Goal: Reduce hallucinated financial figures from ~8% to <2%

**Serving the fine-tuned model:**
- Merge LoRA adapters into base model weights
- Export to GGUF format for Ollama serving (local/on-prem)
- Or serve via vLLM for higher throughput in cloud

---

## 6. Agentic Patterns

Four agentic patterns are implemented in this system, applied at different layers.

---

### 6.1 Pattern 1: ReAct (Reasoning + Acting)

**What it is:** The agent interleaves reasoning steps (Thought) with tool invocations (Action) and observes results (Observation) in a loop until it reaches a final answer.

**When applied:** Every query goes through the ReAct agent. It is the primary orchestration pattern.

**Tools available to the agent:**
- `search(query, filters)` — triggers hybrid retrieval against pgvector
- `extract_metrics(chunks)` — passes chunks to fine-tuned Mistral for structured extraction
- `validate_citation(claim, chunk_id)` — verifies a claim is grounded in a specific chunk
- `fetch_filing(ticker, filing_type, quarter)` — fetches a specific filing if not in index
- `compare_metrics(metric_list)` — computes deltas, ranks, and trends across a list of extracted metrics

**Reasoning loop example:**
```
Query: "Which semiconductor companies are guiding gross margins lower next quarter?"

Thought: I need to find semiconductor companies with margin guidance for upcoming quarter.
         I should filter by sector and search for margin guidance language.
Action:  search("gross margin guidance next quarter", sector="semiconductors", date_filter="last 2 quarters")
Observation: Retrieved 15 chunks from 8 companies.

Thought: I have chunks. Let me extract structured margin figures from each.
Action:  extract_metrics([chunk_1, chunk_2, ..., chunk_15])
Observation: Extracted: NVDA -1.3%, AMD +0.2%, INTC -2.1%, QCOM -0.8%, MRVL not disclosed.

Thought: MRVL did not disclose in transcript. Let me check their 10-Q guidance section.
Action:  search("Marvell gross margin guidance", filing_type="10-Q", ticker="MRVL")
Observation: Found specific margin guidance language in MRVL 10-Q page 34.

Thought: Now I have all data. Companies guiding lower: NVDA, INTC, QCOM. Validate citations.
Action:  validate_citation("NVDA guided 67% gross margin", chunk_id="NVDA_10Q_2024Q4_p42")
Observation: Validated. Exact text found.

Final Answer: {structured response with 3 companies, margins, changes, citations}
```

**Termination conditions:**
- Agent reaches a confident, fully-cited answer
- Agent has exhausted 5 reasoning steps without resolution → returns partial answer with confidence flag
- A tool returns an error 3 times → agent flags the gap and returns what it has

**Why ReAct over a single-pass retrieval:** Financial questions are rarely answerable in one retrieval step. Sector-wide questions require iterative search across multiple companies. The agent decides dynamically how many retrieval rounds are needed.

---

### 6.2 Pattern 2: Query Decomposition

**What it is:** A compound query is broken into atomic sub-queries, each executed independently, then results are merged before passing to the ReAct agent.

**When applied:** Triggered before the ReAct agent when query complexity classifier detects multiple distinct information needs in one query.

**Complexity signals that trigger decomposition:**
- Query contains "AND", "but", "while", "compared to"
- Query asks for comparison across companies or time periods
- Query references two or more distinct metrics

**Decomposition flow:**

```
Input Query: "Which semis beat revenue estimates but guided margins lower,
              and how does this compare to last quarter?"
    ↓
Decomposer (LLM call):
  Sub-query 1: "semiconductor companies revenue beat vs analyst estimates Q4 2024"
  Sub-query 2: "semiconductor gross margin guidance reduction Q4 2024"
  Sub-query 3: "semiconductor revenue beats and margin guidance Q3 2024" (for comparison)
    ↓
Execute sub-queries in parallel (3 concurrent retrieval + extraction calls)
    ↓
Merge results:
  Intersection of sub-query 1 and sub-query 2 → companies matching both conditions
  Delta vs. sub-query 3 → quarter-over-quarter comparison
    ↓
Pass merged context to ReAct agent for final synthesis
```

**Decomposer model:** Small LLM call (Claude Haiku or fine-tuned Mistral) with a structured prompt that outputs a JSON list of sub-queries with their intended retrieval filters.

**Parallelization:** Sub-queries are executed concurrently using async IO. Each sub-query spawns an independent retrieval + extraction chain. Results are collected and merged before synthesis.

**Why this matters:** A single vector search cannot meaningfully answer compound questions. "Companies that beat revenue AND guided margins lower" requires retrieving on two independent axes and intersecting. Without decomposition, the query embedding averages the two intents and retrieves weakly relevant chunks for both.

---

### 6.3 Pattern 3: Self-RAG (Self-Correcting Retrieval)

**What it is:** After retrieval and generation, the system evaluates its own outputs and triggers re-retrieval or reformulation if quality thresholds are not met.

**When applied:** After every ReAct loop completion, before returning the final answer to the user.

**Two evaluation checkpoints:**

**Checkpoint A — Retrieval Relevance Check:**
- After retrieval, before extraction: Score each retrieved chunk for relevance to the query
- Scorer: Small cross-encoder or LLM-as-judge prompt scoring 0–1
- If fewer than 3 chunks score above 0.7 relevance: Reformulate query and re-retrieve
- Reformulation: Synonym expansion, broader date range, different filing type
- Maximum 2 re-retrieval attempts before flagging low-confidence result

**Checkpoint B — Citation Verification:**
- After generation: For each claim in the structured output, verify the cited chunk_id actually contains supporting text
- Verification method: Exact substring match or semantic similarity check between claim and cited text
- If citation fails verification: Mark that specific claim as `"citation_verified": false`
- Flag to downstream: Return the answer but with a `"confidence": "partial"` field
- Do not hallucinate alternative citations — surface the gap

**Self-RAG loop:**
```
Query → Retrieve → [Relevance Check]
                        ↓ Pass (≥3 chunks score >0.7)
                    Extract → Generate → [Citation Check]
                                              ↓ Pass (all citations verified)
                                          Return answer (confidence: high)
                        ↓ Fail (<3 relevant chunks)
                    Reformulate query → Re-retrieve (max 2 attempts)
                        ↓ Still failing after 2 attempts
                    Return partial answer (confidence: low, flag analyst review)
```

**Why citation verification is non-negotiable:** Analysts act on these outputs to make investment decisions. A hallucinated citation — a margin figure attributed to the wrong filing or wrong quarter — is a direct financial risk. The system must either verify or explicitly surface uncertainty.

---

### 6.4 Pattern 4: Adaptive Routing

**What it is:** A lightweight classifier routes each incoming query to the appropriate processing pipeline based on complexity and query type, before any retrieval happens.

**When applied:** First step after receiving a user query.

**Three routes:**

**Route A — Direct Lookup (simple, single-fact queries):**
- Query type: Single metric, single company, specific time period
- Examples: "What was NVIDIA revenue in Q4 2024?", "What is Apple's current cash balance?"
- Pipeline: Single vector search → direct extraction → return (no agent loop, no decomposition)
- Target latency: <1 second

**Route B — Comparative Analysis (compound queries):**
- Query type: Multiple companies, multiple metrics, time comparisons
- Examples: "Which semis are guiding margins lower?", "Compare FAANG revenue growth this quarter vs last"
- Pipeline: Query decomposition → parallel retrieval → ReAct agent → Self-RAG verification
- Target latency: 2–4 seconds

**Route C — Aggregation / Pattern Detection (sector-wide, cross-company):**
- Query type: Sector trends, screening queries, portfolio-level questions
- Examples: "Identify all S&P 500 companies raising capex guidance", "Which healthcare companies mentioned GLP-1 headwinds?"
- Pipeline: Batch retrieval across full ticker universe → extraction loop → aggregation → structured report
- Target latency: 10–30 seconds (async, returns job ID for polling)

**Routing classifier:**
- Simple LLM prompt with few-shot examples classifying query into A/B/C
- Alternatively: lightweight fine-tuned classifier on labeled historical queries (faster, cheaper at scale)
- Classification adds ~50ms overhead — acceptable given the routing savings

**Why routing matters:** Running a full ReAct agent loop with decomposition and self-correction on a simple single-company lookup is wasteful — adds 2+ seconds of unnecessary overhead. Routing ensures simple queries stay fast while complex queries get the full agentic treatment.

---

## 7. System Workflow — End to End

```
1. User submits natural language query via UI or API

2. Query preprocessing:
   - Ticker normalization
   - Temporal resolution (map "last quarter" to Q4 2024)
   - Sector mapping

3. Adaptive routing (Pattern 4):
   - Classify as Route A / B / C

4. [Route A] Direct lookup:
   - Single hybrid search → extraction → return

5. [Route B] Query decomposition (Pattern 2):
   - Decompose into sub-queries
   - Execute sub-queries in parallel
   - Merge results

6. ReAct agent loop (Pattern 1):
   - Reason → search → extract → validate → repeat until confident
   - Maximum 5 iterations

7. Self-RAG verification (Pattern 3):
   - Relevance check on retrieved chunks
   - Citation verification on generated claims

8. Structured response assembly:
   - Pydantic model: {answer, companies[], metrics[], citations[], confidence, query_id}

9. Logging (Langfuse):
   - Log: query, retrieved chunks, latency per stage, token count, cost

10. Return response to user:
    - Answer text + structured data + cited source documents
```

---

## 8. API Design

### 8.1 Endpoints

**`POST /query`**
- Input: `{query: str, filters: {tickers[], sectors[], date_from, date_to, filing_types[]}}`
- Output: `{query_id, answer, companies[], citations[], confidence, latency_ms}`
- Synchronous for Route A and B queries

**`POST /query/async`**
- Input: Same as `/query`
- Output: `{job_id}` — for Route C aggregation queries
- Poll with `GET /query/status/{job_id}`

**`GET /query/status/{job_id}`**
- Output: `{status: pending|processing|complete, result?}`

**`GET /query/history`**
- Returns recent query history with quality scores

**`POST /feedback`**
- Input: `{query_id, rating: 1-5, correction?: str}`
- Used to collect human labels for fine-tuning improvement loop

### 8.2 Response Schema

Every query response returns a consistent Pydantic-validated structure:

```
QueryResponse:
  query_id:         str
  answer:           str                    (human-readable summary)
  confidence:       high | medium | low
  companies:        list[CompanyMetric]
  citations:        list[Citation]
  retrieval_stats:  {chunks_retrieved, chunks_used, retrieval_latency_ms}

CompanyMetric:
  ticker:           str
  company_name:     str
  metric_name:      str
  value:            float
  unit:             str
  period:           str
  change_vs_prior:  float | null
  citation_id:      str

Citation:
  citation_id:      str
  ticker:           str
  filing_type:      str
  filing_date:      date
  page_number:      int
  section:          str
  excerpt:          str                    (exact quote, max 200 chars)
  verified:         bool
```

---

## 9. Observability & Evaluation

### 9.1 Per-Request Tracing (Langfuse)

Every query logs the following spans:
- `preprocessing` — query normalization, routing classification
- `retrieval` — hybrid search latency, number of chunks returned
- `reranking` — reranker latency, score distribution
- `agent_loop` — number of iterations, tools called
- `extraction` — model inference latency, token counts
- `citation_check` — verification pass/fail per citation

### 9.2 Quality Metrics

| Metric | Definition | Target | Alert Threshold |
|--------|-----------|--------|-----------------|
| Retrieval Precision@5 | % of top-5 chunks containing answer-relevant content | ≥85% | <80% |
| Faithfulness | Answer claims grounded in retrieved chunks (RAGAS) | ≥0.88 | <0.82 |
| Citation Precision | % of citations verified against source text | ≥96% | <93% |
| Extraction Accuracy | % of financial figures correctly extracted vs. manual | ≥94% | <90% |
| p95 Latency | 95th percentile end-to-end response time | <3s | >5s |
| Cost per Query | Average USD cost per API call | <$0.05 | >$0.10 |

### 9.3 Evaluation Harness

**Nightly RAGAS evaluation:**
- Sample 50 queries from production logs each night
- Run through RAGAS pipeline: faithfulness, answer relevance, context precision, context recall
- Store scores in PostgreSQL, visualize in Grafana dashboard
- Alert via Slack if any metric drops below threshold

**Weekly manual review:**
- Analyst team reviews 10% of production queries
- Rate answer quality 1–5
- Flag any incorrect financial figures for fine-tuning data collection

**CI regression gates (GitHub Actions):**
- On every PR: run evaluation suite against 100-query golden test set
- Block merge if: faithfulness < 0.82, citation precision < 93%, p95 latency > 5s

### 9.4 Cost Monitoring

- Track token usage per request (input tokens, output tokens separately)
- Compute cost: `(input_tokens × input_price) + (output_tokens × output_price)`
- Daily spend dashboard with 7-day rolling average
- Alert if daily spend exceeds 20% above 7-day average (anomaly detection)
- Identify and log top-10 most expensive queries daily for optimization

---

## 10. Infrastructure

### 10.1 Component Map

| Component | Technology | Role |
|-----------|-----------|------|
| Vector + Relational DB | PostgreSQL + pgvector | Document storage, hybrid retrieval |
| Embedding model | HuggingFace (fine-tuned bge-large) | Query and document encoding |
| Generation model | HuggingFace (fine-tuned Mistral 7B) | Structured metric extraction |
| Reranker | cross-encoder/ms-marco (fine-tuned) | Result reranking |
| Agent orchestration | LangGraph | ReAct loop, tool calling, state management |
| API server | FastAPI | HTTP endpoints, async job queue |
| Observability | Langfuse | Tracing, cost tracking, quality dashboards |
| Evaluation | RAGAS | Automated quality measurement |
| Document parsing | PyMuPDF + Unstructured.io | PDF/HTML extraction |
| Task queue | Celery + Redis | Async Route C aggregation jobs |
| Model serving | Ollama (GGUF) or vLLM | Fine-tuned model inference |
| Frontend | Streamlit (MVP) → React (production) | Analyst query interface |

### 10.2 pgvector Indexing Strategy

- **HNSW index** on embedding column: `m=16, ef_construction=64` — good recall/speed tradeoff
- **GIN index** on tsvector column: Fast full-text search
- **B-tree index** on `(ticker, filing_date, filing_type)`: Enables fast metadata filtering
- Partition `document_chunks` by `filing_type` — querying transcripts only vs. all filings is common pattern

### 10.3 Scalability Targets

| Scale | Docs | Chunks | pgvector viable? | Notes |
|-------|------|--------|-----------------|-------|
| MVP | 50 tickers, 200 filings | ~20K | Yes | Single PostgreSQL instance |
| Phase 2 | 500 tickers, 2K filings | ~200K | Yes | HNSW index, single large instance |
| Phase 3 | 5K tickers, 20K filings | ~2M | Needs review | Consider Weaviate or dedicated vector DB |

Start with single PostgreSQL instance. Migrate only when query latency degrades past target.

---

## 11. Development Phases

### Phase 1 — Core RAG (Weeks 1–2)
- Set up PostgreSQL + pgvector
- Build ingestion pipeline for 10 tickers (SEC EDGAR API → parse → chunk → embed → store)
- Implement hybrid retrieval (vector + FTS) with RRF merge
- Implement cross-encoder reranking
- Build FastAPI `/query` endpoint with Pydantic response schema
- Integrate off-the-shelf embedding model (bge-large-en-v1.5, no fine-tuning yet)
- Use GPT-4o or Claude for generation (baseline, before fine-tuning)
- Build Streamlit UI for analyst testing
- **Deliverable:** Working RAG over 10 companies, citations in responses

### Phase 2 — Agentic Patterns (Weeks 3–4)
- Implement ReAct agent loop with LangGraph (search, extract, validate tools)
- Add adaptive routing classifier (Routes A / B / C)
- Implement query decomposition for compound queries
- Add self-RAG citation verification
- Add query preprocessing (ticker normalization, temporal resolution)
- **Deliverable:** Full agentic query pipeline, compound query support

### Phase 3 — Observability (Week 5)
- Integrate Langfuse tracing across all pipeline stages
- Build RAGAS nightly evaluation job
- Set up Grafana dashboards for latency, cost, quality
- Add Slack alerting for threshold breaches
- Implement GitHub Actions CI with regression gates
- **Deliverable:** Full observability, automated quality monitoring

### Phase 4 — HuggingFace Fine-Tuning (Weeks 6–7)
- Collect and label embedding fine-tuning dataset (2,000 query-passage triplets)
- Fine-tune bge-large-en-v1.5 on financial retrieval task
- Evaluate: retrieval precision@5 before vs. after fine-tuning
- Collect extraction fine-tuning dataset (2,000 transcript → JSON pairs)
- SFT fine-tune Mistral 7B with QLoRA for structured metric extraction
- DPO fine-tune on 500 preference pairs for citation accuracy
- A/B test: off-the-shelf vs. fine-tuned on production query set
- **Deliverable:** Fine-tuned embedding and generation models with benchmarks

### Phase 5 — Scale to 500 Tickers (Week 8)
- Expand ticker universe to 500 companies
- Implement async ingestion pipeline with daily EDGAR RSS polling
- Add 8-K filing support for real-time material event detection
- Implement Slack alerting for high-relevance 8-K signals (competitor intelligence)
- Load test: validate latency and cost targets at scale
- **Deliverable:** Production-ready system, 500 companies, daily updates

---

## 12. Key Design Decisions & Trade-offs

### pgvector vs. Dedicated Vector DB
- **Chosen:** pgvector
- **Why:** Single system for metadata filtering + vector + FTS. Eliminates synchronization complexity between vector DB and relational DB. Sufficient for 200K chunks (Phase 1–2 scope).
- **Trade-off:** Lower maximum throughput than Pinecone at 1M+ chunk scale. Acceptable for hedge fund use case (not consumer-scale traffic).
- **Migration path:** If Phase 3 scale requires it, migrate vectors to Weaviate while keeping relational metadata in PostgreSQL.

### HuggingFace Models vs. OpenAI APIs
- **Chosen:** HuggingFace fine-tuned models
- **Why:** Domain fine-tuning delivers measurably better financial retrieval. Data privacy — earnings analysis queries should not leave controlled infrastructure. Long-term cost — inference cost drops to near-zero after GPU amortization.
- **Trade-off:** Higher upfront investment (fine-tuning time, GPU cost, infrastructure). Use OpenAI as baseline in Phase 1, replace with fine-tuned models in Phase 4.

### LangGraph vs. LangChain LCEL vs. Custom
- **Chosen:** LangGraph
- **Why:** ReAct agent with tool calling requires stateful graph execution with conditional branching (retry on failure, max iterations). LangGraph handles this natively. LCEL is better for linear chains.
- **Trade-off:** Steeper learning curve than LCEL. More boilerplate than simple LangChain chains. Worth it for the control flow flexibility needed in financial agentic loops.

### Synchronous vs. Async for Route C Queries
- **Chosen:** Async with job polling for Route C (sector-wide aggregation)
- **Why:** Aggregating across 500 companies cannot complete in <3s. Analyst workflows accept async for broad market scans (they query then review results 30 seconds later).
- **Trade-off:** More complex API design (job queue, status endpoint). Necessary for correctness at scale.

---

## 13. Success Criteria

The system is considered production-ready when all of the following are met:

| Criterion | Target |
|-----------|--------|
| Extraction accuracy (financial figures) | ≥94% vs. manual ground truth |
| Citation precision (verified citations) | ≥96% |
| p95 end-to-end latency (Route A) | <1s |
| p95 end-to-end latency (Route B) | <3s |
| Cost per query (Route B) | <$0.05 |
| RAGAS faithfulness | ≥0.88 |
| Fine-tuned model improvement vs. baseline | ≥10% retrieval precision gain |
| Ticker coverage | 500 companies, all major US exchanges |
| Ingestion freshness | Filings available within 1 hour of EDGAR publication |
| System uptime | ≥99.5% |

---

## 14. Out of Scope (This Project)

The following are explicitly not included in Project 1 and will be addressed in later projects:

- **Real-time earnings call transcription** (live audio) — Project 5 (real-time multimodal)
- **Algorithmic trading signal generation and execution** — Separate system, requires different regulatory treatment
- **Portfolio-level risk aggregation** — Requires local SLM for GDPR/CCPA compliance (Project 2)
- **Retail investor-facing consumer product** — Different SLA, cost model, and UI requirements (Project 1C variant)
- **International filings** (20-F, 6-K non-US companies) — Phase 3+ extension

---

*End of Specification Document*
