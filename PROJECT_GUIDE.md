# Earnings Intelligence RAG — Project Guide

> A single document you can read to understand — and explain — this entire project:
> what it does, why each technology was chosen, how it works, what "done" means,
> what guardrails it needs, and how to answer questions about it.

---

## 1. Goal

**Problem.** Equity analysts at hedge funds manually read 500+ earnings transcripts,
10-K and 10-Q filings every quarter — roughly **20 hours per analyst per quarter**. That
creates four real costs:

| Problem | Consequence |
|---|---|
| Signal latency | Insights arrive days after a filing publishes |
| Coverage gaps | Analysts can only cover a handful of companies deeply |
| Inconsistency | Different analysts extract the same metric differently |
| Cross-company blindness | Sector-wide patterns ("all semis guiding margins lower") are invisible |

**Goal.** Let an analyst ask a question in plain English across hundreds of company
filings and get back a **structured, cited, verifiable answer in under 3 seconds**.

**The one-sentence version:**
> *Ask a question about any company's SEC filings; get an answer that quotes and cites
> the exact source passage, so an analyst can trust and verify it.*

**Explicit non-goal:** this system **does not give investment advice** and **does not
trade**. It retrieves and summarizes public disclosures. A human makes every decision.

---

## 2. How it works (implementation logic)

### 2.1 The two halves

```mermaid
flowchart LR
    subgraph INGEST["INGESTION — runs offline, builds the index"]
        A[SEC EDGAR API] --> B[Raw filing HTML]
        B --> C[Clean text]
        C --> D["Chunks<br/>350 words, 75 overlap"]
        D --> E["Embeddings<br/>768-dim vectors"]
        E --> F[(PostgreSQL<br/>+ pgvector)]
    end

    subgraph QUERY["QUERY — runs per question"]
        Q[Analyst question] --> H1[Vector search<br/>by meaning]
        Q --> H2[Full-text search<br/>by keyword]
        H1 --> RRF[RRF fusion<br/>top 20]
        H2 --> RRF
        RRF --> RK[Cross-encoder rerank<br/>top 5]
        RK --> LLM[Claude<br/>+ citation enforcement]
        LLM --> ANS[Cited answer]
    end

    F -.reads.-> H1
    F -.reads.-> H2
```

### 2.2 Ingestion pipeline — 5 steps

```mermaid
flowchart TD
    R["run.py<br/>(orchestrator)"] --> S1
    S1["1 · fetch_edgar.py<br/>ticker → CIK → download 10-K HTML"] --> S2
    S2["2 · parse.py<br/>strip HTML → clean text"] --> S3
    S3["3 · chunk.py<br/>split into overlapping chunks"] --> S4
    S4["4 · embed_store.embed()<br/>chunk → 768-dim vector"] --> S5
    S5["5 · embed_store.store_chunks()<br/>INSERT into Postgres"] --> DB[(document_chunks)]
```

**Why chunk?** Three independent reasons: the embedding model caps at ~512 tokens; one
vector for a whole 10-K would be a meaningless *average* of everything in it; and you
only feed the top ~5 chunks to the LLM, so smaller is cheaper and more focused.

**Why overlap?** So a sentence spanning a boundary survives intact in at least one chunk:

```
   ...gross margin guidance for  |  the next quarter is 67%...
        chunk 0 ends here        ^  chunk 1 starts here
   Without overlap, a query for "gross margin guidance next quarter"
   matches NEITHER half well. With 75-word overlap, it matches one fully.
```

Sliding window with `chunk_words=350`, `overlap_words=75` → step = **275**:

```
chunk 0: words[  0 : 350]
chunk 1: words[275 : 625]   ← 75 words repeated from chunk 0
chunk 2: words[550 : 900]   ← 75 words repeated from chunk 1
```

### 2.3 Retrieval — why two searches, not one

Every chunk row stores **two** searchable representations of the same text:

| Column | Type | Finds things by | Catches |
|---|---|---|---|
| `embedding` | `vector(768)` | **meaning** | "margin compression" ≈ "gross profit declined" |
| `fts` | `tsvector` | **exact terms** | "EPS", "capex", "NVDA", "Item 7A" |

Each alone has a blind spot. Vector search misses exact tickers and acronyms; keyword
search misses paraphrase. So we run both and fuse.

**Reciprocal Rank Fusion (RRF):**

```
score(chunk) = Σ over both lists of   1 / (k + rank_in_that_list)      k = 60
```

Why not just add the raw scores? Cosine similarity (0–1) and `ts_rank` (unbounded, usually
tiny) live on completely different scales — adding them lets one silently dominate. RRF
discards the scores and uses only **rank position**, which is scale-free. `k=60` damps the
top rank so #1 doesn't overwhelm everything.

### 2.4 Reranking — the two-stage funnel

```mermaid
flowchart LR
    A["200,000 chunks"] -->|"bi-encoder<br/>fast, approximate"| B["20 candidates"]
    B -->|"cross-encoder<br/>slow, accurate"| C["5 final chunks"]
    C --> D["LLM"]
```

- A **bi-encoder** embeds query and chunk *separately*, then compares vectors. Fast (vectors
  are precomputed) but it never saw the pair together.
- A **cross-encoder** reads `(query, chunk)` as **one input** and scores relevance directly.
  Far more accurate, far too slow to run over everything.

So: bi-encoder narrows the field, cross-encoder picks the winners. This funnel is how
essentially every production search system is built.

### 2.5 The two encoders — a worked example

**Important distinction:** chunking and encoding are *separate* steps. `chunk.py` splits
text with plain Python — no model. The encoders then work on those chunks.

```
text            → [chunk.py]        → chunks   (pure Python, no ML)
chunk           → [bi-encoder]      → vector   (SentenceTransformer)
(query, chunk)  → [cross-encoder]   → score    (CrossEncoder)
```

Say a 10-K produced three chunks:

| id | text |
|---|---|
| C1 | "Gross margin was 46.2% in fiscal 2024, compared to 44.1% in 2023." |
| C2 | "We employ approximately 164,000 full-time equivalent employees." |
| C3 | "Total net sales increased 2% to $391.0 billion during 2024." |

**At ingest**, the bi-encoder encodes each chunk into a vector stored in Postgres.

**At query time** — *"How profitable were product sales?"*

Stage 1, **bi-encoder** (compares vectors by cosine):

| chunk | cosine |
|---|---|
| C1 | **0.71** |
| C3 | **0.68** ← nearly tied with C1 |
| C2 | 0.21 |

C1 and C3 are almost indistinguishable. The bi-encoder encoded each chunk *before
knowing the question*, so "margin" and "net sales" both just look like "financial results."

Stage 2, **cross-encoder** (reads each pair together):

| pair | score | reasoning |
|---|---|---|
| (query, C1) | **8.4** | margin **is** profitability — answers directly |
| (query, C3) | **2.1** | revenue ≠ profitability — related, doesn't answer |
| (query, C2) | **−6.3** | headcount — irrelevant |

**That's the value.** 0.71 vs 0.68 was a coin flip; 8.4 vs 2.1 is decisive.

**Why not use the cross-encoder for everything?**

| | Bi-encoder | Cross-encoder |
|---|---|---|
| Work at ingest | embed 200k chunks once | nothing (impossible) |
| Work per query | 1 encode + index lookup | 200,000 forward passes |
| Time per query | **~10 ms** | **~17 minutes** |

Hence the funnel: bi-encoder 200,000 → 20, cross-encoder 20 → 5.

### 2.6 The agentic layer (Milestone D)

Not every question needs the same machinery. A router classifies first:

```mermaid
flowchart TD
    Q[Analyst question] --> R{Router<br/>Haiku classifier}
    R -->|direct| D["Single retrieval<br/>→ answer<br/><i>fast path</i>"]
    R -->|comparative| C[Decompose into<br/>sub-queries]
    R -->|aggregation| C
    C --> P["Retrieve each<br/>sub-query"]
    P --> M["Merge + dedup<br/>chunks"]
    M --> G[One cited answer<br/>over merged evidence]
    D --> V[Verify citations]
    G --> V
    V --> OUT[Answer + confidence]
```

**Pattern 4 — Adaptive routing.** Running decomposition on *"What was Apple's revenue?"*
wastes 2+ seconds for no benefit. Routing keeps simple queries fast and reserves the heavy
path for queries that need it. Costs ~50ms; saves far more.

**Pattern 2 — Query decomposition.** *"Which semis beat revenue but guided margins lower?"*
embedded whole **averages two intents** into one blurry vector that retrieves weakly for
both. Splitting into atomic sub-queries lets each retrieve cleanly, then we answer over the
merged evidence.

**Pattern 3 — Self-RAG.** Already covered by Milestone C's citation verification: the
system checks its own output and flags unsupported claims rather than hiding them.

**Both agents fail safe** — if the router or decomposer errors, it falls back to a plain
direct query. An agent that breaks the whole system when its classifier hiccups is worse
than no agent.

### 2.7 Observability & evaluation (Milestone E)

Every query writes a trace to `query_logs`: per-stage latency, token counts, cost,
confidence, citations verified, and whether it refused.

```
Trace
 ├── span("retrieval")   →  120 ms
 ├── span("rerank")      →   80 ms
 ├── span("generation")  → 1400 ms   ← the LLM dominates; optimize here first
 ├── tokens in/out       →  4,210 / 380
 └── cost                →  $0.0183
```

**Why per-stage timing matters:** without it, "queries are slow" is unactionable. With it,
you can see the LLM is 88% of latency, so caching or a smaller model beats optimizing the
vector index.

**Evaluation** runs a fixed golden set and produces a single **pass/fail gate**:

| Metric | Target |
|---|---|
| Answer/refuse correct | 100% of golden cases |
| Citation precision | ≥ 96% |
| Latency p95 | < 3000 ms |

That gate is what CI would block a merge on. **Guardrails you don't test aren't guardrails.**

### 2.8 The application layer — one command, three screens

Everything above is libraries. This is what a user actually touches.

**Single entry point.** `python main.py` bootstraps and launches in four steps:

```mermaid
flowchart LR
    A["1 · Environment<br/>.env, API key, DB URL"] --> B["2 · Database<br/>connect, pgvector,<br/>apply schema"]
    B --> C["3 · Index<br/>ingest if empty<br/>(per config.yaml)"]
    C --> D["4 · UI<br/>launch Streamlit"]
```

Behaviour is declared in `config.yaml` (which companies, which filing type, whether to
auto-ingest); secrets stay in `.env`. Each step prints `[OK]` / `[FAIL]` with a fix hint, so
a broken setup tells you *what* to fix instead of dumping a traceback.

**Three screens:**

| Tab | Purpose |
|---|---|
| **💬 Ask** | The analyst workflow — question in, cited answer out, every source expandable with a ✅/❌ verification badge |
| **📥 Ingest** | Self-service indexing: type a company *name*, pick the match, watch the pipeline run |
| **📈 Metrics** | The observability layer surfaced — query volume, avg latency, avg cost, refusals, recent queries |

**Company name → ticker resolution.** Analysts think in names ("Apple"), EDGAR works in
tickers and CIKs. `resolve.py` searches SEC's `company_tickers.json` (~10,000 companies)
with layered scoring:

```
exact ticker  >  exact name  >  name prefix  >  substring  >  fuzzy similarity
```

That ordering is what makes *"apple"* return **Apple Inc.** rather than *Applied Materials*.

> **Design note worth defending in an interview:** there's an authoritative lookup table
> for this, so we use it — no LLM. An `agent_pick()` fallback exists for genuinely
> colloquial input ("the iPhone company"), but reaching for a model when a table gives an
> exact answer adds cost, latency and a failure mode for nothing.

**Live progress.** `ingest_ticker()` accepts an `on_progress(fraction, message)` callback
and embeds in batches of 32, so the UI shows real progress rather than a spinner that might
be hung. The CLI passes no callback and prints as before — one code path, two front ends.

### 2.9 Cross-vocabulary retrieval — expansion + fine-tuning

**The problem** (discovered live): a query for *"NFLX gross margins"* returned nothing —
because Netflix reports **operating margin** and **cost of revenues**, never "gross margin."
Different companies name the same concept differently:

```
Apple    → "gross margin"
Netflix  → "operating margin", "cost of revenues"
a bank   → "net interest margin"
```

A query for "margin" should reach all of them. Two solutions, at two different layers:

**Solution 1 — Query expansion (a lookup layer).** Before searching, expand the query with
related line items:

```
"margin"  →  query + ["operating margin", "gross margin", "cost of revenues", ...]
             ↑ enriches the embedding        ↑ OR'd into the keyword search
```

Implemented in `expand.py` as a static dictionary (instant, free, **auditable** — you can
show exactly why "margin" expanded to those terms), with an optional Haiku fallback for
phrasings the dictionary misses. Expansion widens **recall**; the reranker then restores
**precision** on the original question.

**Solution 2 — Fine-tuning the embedding model (Milestone F).** Instead of *listing*
synonyms, teach the embedding space that these concepts are related, so "margin" retrieves
"operating margin" with no explicit expansion at all.

```mermaid
flowchart LR
    A["real chunks"] -->|"Claude writes<br/>the question each answers"| B["(query, passage)<br/>training pairs"]
    B -->|"MultipleNegativesRankingLoss"| C["fine-tuned<br/>bge-earnings"]
    C --> D["evaluate:<br/>base vs fine-tuned<br/>P@1, P@3, MRR"]
```

- **Bootstrapped labels** — no manual annotation; Claude generates a realistic analyst
  question for each chunk, giving `(query, passage)` positives.
- **In-batch negatives** — MultipleNegativesRankingLoss treats the *other* passages in each
  batch as negatives, so we only supply positives.
- **Measured** — `evaluate.py` reports precision before vs after on held-out queries. No
  number, no adoption.

**⚠️ Adopting a fine-tuned model requires re-ingesting.** Fine-tuning creates a new,
incompatible embedding space — old and new vectors aren't comparable. So you must
`TRUNCATE document_chunks` and re-embed everything. The dimension stays 768, so the schema
is unchanged; only the contents must be regenerated.

**When to use which:** expansion is a *known, auditable mapping* — ship it now. Fine-tuning
is *learned domain understanding* — worth it when retrieval precision is measurably too low
across the board, and it needs training data + compute. The rule: **fine-tune when the model
lacks domain understanding and you have data; use a dictionary when you need an auditable
mapping.**

---

## 3. Tech stack — what and *why*

### 3.1 Storage: PostgreSQL + pgvector

| | |
|---|---|
| **What** | Postgres with the `pgvector` extension |
| **Purpose** | Stores chunk text, its embedding, its keyword index, and all metadata in **one row** |
| **Why this** | Hybrid search + metadata filtering (`WHERE ticker='NVDA' AND filing_date > …`) becomes **one SQL query**. A separate vector DB would mean syncing two systems and stitching results in app code. |
| **Why not Pinecone/Weaviate** | They win above ~1M vectors. This project peaks around 200K chunks — well inside pgvector's comfort zone. Simplicity beats scale you won't use. |
| **Why not Redis** | Redis vector search is real and fast, but keeps the index **in RAM** (expensive at this size) and makes hybrid + SQL filtering harder. Right tool for sub-ms lookups, wrong tool here. |
| **Migration path** | If we ever exceed ~1M chunks, move vectors to Weaviate and keep metadata in Postgres. |

### 3.2 Embedding model: `BAAI/bge-base-en-v1.5`

| | |
|---|---|
| **Purpose** | Turns each chunk (and each query) into a 768-dim vector so we can search by meaning |
| **Why this model** | Top-tier on the MTEB retrieval benchmark, open-source, runs locally (no per-call cost, no data leaves our infra), and 768 dims keeps pgvector storage manageable |
| **Why not OpenAI embeddings** | Would send every filing chunk to a third party and add cost per ingest; a local model is free after download and keeps data in-house |
| **Key detail** | BGE expects an **instruction prefix on queries but not on stored passages**. Handled once in `hybrid.QUERY_PREFIX`. |
| **Upgrade path** | Fine-tune on financial query→passage pairs (spec Phase 4). Expected +5–15% precision. |

### 3.3 Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`

| | |
|---|---|
| **Purpose** | Re-scores the top-20 candidates by reading query + chunk together, returns top-5 |
| **Why this model** | Small and fast (only runs on 20 pairs), trained on MS MARCO (a search-relevance dataset), open-source and local |
| **Why needed** | Vector similarity optimizes for *embedding proximity*, not *answer relevance*. A chunk mentioning "margin" in a risk-factors section is semantically close but doesn't answer a guidance question. The cross-encoder catches that. |

### 3.4 Generation: Claude via the Anthropic API

| | |
|---|---|
| **Purpose** | Reads the top-5 chunks and writes the answer + citations |
| **Model** | `claude-sonnet-5` — strong reasoning and instruction-following at moderate cost |
| **Why an API model at all** | Answer quality and reliable structured output are the hardest parts of RAG. Self-hosting a competitive generation model needs a GPU, serving infra, and ongoing ops. Using an API means **one line of code instead of a week of infrastructure** — so we spend our effort on retrieval quality, which is what actually determines RAG performance. |
| **Why Claude specifically** | Excellent instruction-following (critical for "answer ONLY from these passages"), reliable structured/JSON output, strong long-context handling for multi-chunk reasoning |
| **The trade-off, stated honestly** | Per-query cost, data leaves our infrastructure, and a network dependency. Acceptable here because filings are **public documents** — no confidential data is transmitted. |
| **Migration path** | Spec Phase 4 replaces this with a fine-tuned Mistral 7B served locally, for cost and data control. **Build with the API first, optimize later** — you can't tell whether fine-tuning helped without a baseline to beat. |

### 3.5 Everything else

| Layer | Choice | Why |
|---|---|---|
| Data source | SEC EDGAR API | Free, public, authoritative, no MNPI risk |
| HTML parsing | BeautifulSoup + lxml | Simple and sufficient for Phase 1 |
| Structured output | Pydantic | Schema validation on LLM output — turns "hopefully JSON" into a guarantee |
| API | FastAPI | Async, automatic OpenAPI docs, Pydantic-native |
| UI | Streamlit | Fastest path to a demo an analyst can actually click |
| Evaluation | RAGAS | Standard RAG metrics: faithfulness, answer relevance, context precision |
| Tracing | Langfuse | Per-stage latency, token cost, quality over time |

---

## 4. Acceptance criteria

### 4.1 Per-milestone "done"

| Milestone | Done when |
|---|---|
| **A · Ingestion** | `python -m src.ingest.run AAPL` completes; `document_chunks` has rows; **re-running does not duplicate them** |
| **B · Retrieval** | `python -m src.retrieve.run "..." --compare` returns relevant chunks; hybrid visibly beats vector-only on keyword queries |
| **C · Answers** | `/query` returns valid Pydantic `{answer, citations[], confidence}`; every citation resolves to a real chunk |
| **D · Agentic** | Compound queries decompose correctly; routing sends simple queries down the fast path |
| **E · Observability** | Every query traced per-stage; RAGAS runs nightly; CI blocks a merge on metric regression |
| **UI · Application** | `python main.py` boots end-to-end; a new company can be indexed from the Ingest tab without touching a terminal |
| **F · Fine-tuning** | Fine-tuned models measurably beat the off-the-shelf baseline on a held-out set |

# 1. Build training data (now generates formal + COLLOQUIAL questions per chunk)
python -m finetune.generate_pairs --n 150

# 2. Fine-tune the embedding model (CPU works; keep --n small first time)
python -m finetune.train --epochs 2

# 3. Prove it helped — before/after P@1, P@3, MRR on held-out queries
python -m finetune.evaluate
Then adopt it (required — fine-tuned vectors are a new, incompatible space):


# 4. point the app at the new model
#    in .env:   EMBEDDING_MODEL=./models/bge-earnings

# 5. re-embed everything (old vectors are now meaningless)
psql $DB -c "TRUNCATE document_chunks CASCADE;"
python -m src.ingest.run NFLX AAPL MSFT

# 6. re-run the query that failed
python -m src.generate.run "Is Netflix making money?" --ticker NFLX

### 4.2 System-level targets (from the spec)

| Criterion | Target |
|---|---|
| Retrieval precision@5 | ≥ 85% |
| Extraction accuracy (financial figures) | ≥ 94% vs manual ground truth |
| Citation precision (verified citations) | ≥ 96% |
| RAGAS faithfulness | ≥ 0.88 |
| p95 latency — simple lookup | < 1s |
| p95 latency — comparative query | < 3s |
| Cost per query | < $0.05 |
| Ingestion freshness | Filing indexed within 1 hour of EDGAR publication |

---

## 5. Guardrails

A financial RAG system that analysts act on needs guardrails at **five** layers. A wrong
number attributed to the wrong quarter is a direct financial risk.

### 5.1 Grounding guardrails — stop hallucination

| Guardrail | How |
|---|---|
| **Citation enforcement** | Every claim must carry a `chunk_id`. Enforce via Pydantic schema — an answer without citations is invalid output, not a warning. |
| **Citation verification** | After generation, check the cited chunk actually contains supporting text (exact substring or semantic match). If not → mark `citation_verified: false`. |
| **Never invent a substitute citation** | If verification fails, **surface the gap**. Do not let the model pick a different chunk to "make it work." |
| **Refuse outside context** | System prompt: answer *only* from the provided passages. If they don't contain the answer, say so. |
| **"I don't know" is a valid answer** | An explicit no-answer path beats a confident wrong one. Non-negotiable in finance. |

### 5.2 Retrieval guardrails — don't answer on bad context

| Guardrail | How |
|---|---|
| **Relevance threshold** | If fewer than 3 chunks score above ~0.7, don't answer — reformulate and re-retrieve. |
| **Bounded retries** | Max 2 re-retrieval attempts, then return a low-confidence partial answer flagged for analyst review. |
| **Confidence labelling** | Every response carries `high` / `medium` / `low` so the UI can warn the user. |
| **Freshness surfaced** | Always show the filing date. An answer from a 2022 10-K must not look current. |

### 5.3 Numerical guardrails — finance-specific and critical

| Guardrail | How |
|---|---|
| **Never let the LLM do arithmetic** | Extract figures verbatim; compute deltas, growth rates and rankings **in Python**. LLMs are unreliable calculators. |
| **Verify extracted numbers** | Every figure must appear literally in the cited chunk (regex/string check). |
| **Unit and period checks** | Validate millions vs billions, fiscal vs calendar quarter, restated vs original. A units error is a 1000× error. |

### 5.4 Input & output guardrails

| Guardrail | How |
|---|---|
| **Prompt-injection defense** | Filings are **untrusted input**. A document could contain "ignore previous instructions." Wrap retrieved text in clear delimiters and instruct the model to treat it as **data, never instructions**. |
| **Schema validation** | Pydantic-validate every response. Malformed output → retry, never pass through. |
| **No investment advice** | Block/deflect "should I buy X?" This is a research tool, not a financial adviser — a regulatory line, not a stylistic one. |
| **Query limits** | Cap query length; reject empty/nonsense input before spending tokens. |

### 5.5 Operational & compliance guardrails

| Guardrail | How |
|---|---|
| **Cost caps** | Per-query token ceiling + daily spend limit with alerting. One runaway loop can burn a budget. |
| **Timeouts & retries** | Per-stage timeouts, exponential backoff, circuit breaker on repeated failures. |
| **Rate limiting** | Respect SEC's ~10 req/sec and the Anthropic API's limits. |
| **Full audit trail** | Log every query, retrieved chunks, answer, cost and latency to `query_logs` — reproducibility is a compliance requirement. |
| **Public data only** | Only SEC public filings. **No material non-public information (MNPI)** ever enters the index. |
| **Secrets hygiene** | API keys in `.env` only, never in source. `.env` is gitignored. |
| **CI quality gates** | Block merges when faithfulness < 0.82 or citation precision < 93%. Guardrails you don't test aren't guardrails. |

---

## 6. Interview questions

### Chunking & embeddings

**Q. Why chunk documents in a RAG system?**
Three independent reasons: the embedding model's input limit; retrieval precision (a
whole-document vector is a meaningless average); and LLM cost/focus. Naming all three
signals real understanding.

**Q. How do you choose chunk size?**
A precision/context trade-off bounded by the model's max tokens. Too small loses context;
too large dilutes the vector and wastes tokens. Start at ~300–500 tokens and **tune against
a retrieval eval set** — never guess.

**Q. What is overlap and why?**
Consecutive chunks share N words so content straddling a boundary survives intact in at
least one chunk. Cost: duplicated storage and near-duplicate results.

**Q. What is an embedding?**
A dense vector representing text's meaning, positioned so semantically similar texts are
close together.

**Q. Why normalize embeddings?**
Unit-length vectors make cosine similarity equal the dot product (faster), match a
cosine-based index, and remove length/magnitude bias.

**Q. Model outputs 768 dims but the column is `vector(1024)` — what happens?**
The insert fails; pgvector enforces dimension. Changing embedding models means changing
the column **and re-embedding everything**. You can't mix dimensions in one index.

### Retrieval

**Q. Why hybrid search instead of just vector search?**
Vector search misses exact terms (tickers, acronyms, metric names); keyword search misses
paraphrase. Financial queries need both — "NVDA gross margin" needs the exact ticker *and*
the semantic concept.

**Q. What is RRF and why not just add the scores?**
RRF fuses ranked lists using `1/(k+rank)`. Raw scores from different systems are on
incomparable scales, so summing lets one dominate arbitrarily. RRF uses only rank position,
which is scale-free.

**Q. Bi-encoder vs cross-encoder?**
Bi-encoder embeds query and document separately — fast, precomputable, scales to millions.
Cross-encoder reads both together — much more accurate, far too slow at scale. Hence the
two-stage funnel: bi-encoder retrieves 20, cross-encoder reranks to 5.

**Q. Why not skip retrieval and put the whole 10-K in the context window?**
Cost (100k+ tokens per query), latency, and the "lost in the middle" effect where models
attend poorly to mid-context content. It also doesn't scale to 500 companies.

### System design

**Q. Why pgvector instead of a dedicated vector database?**
Hybrid search + metadata filtering in one SQL query; one system instead of two to keep in
sync; sufficient to ~1M vectors. Migrate only when measurements say to.

**Q. Why use an LLM API instead of self-hosting?**
Answer quality and structured-output reliability dominate RAG performance, and self-hosting
a competitive model costs GPUs and ops. Use the API to get a working baseline fast, then
fine-tune a local model in a later phase — you need the baseline to prove the fine-tune helped.

**Q. How do you stop hallucination?**
Layered: constrain the model to retrieved context; enforce citations via schema; verify each
citation against source text post-generation; refuse when retrieval is weak; never let the
LLM do arithmetic.

**Q. How do you evaluate a RAG system?**
Separate retrieval from generation. Retrieval: precision@k, recall@k, NDCG. Generation:
RAGAS faithfulness, answer relevance, context precision. Then gate CI on thresholds so
regressions can't ship.

**Q. You re-run ingestion on the same document — what breaks?**
Duplicate chunks, if the insert isn't idempotent. Fix with a unique constraint on
`(filing_id, chunk_index)` plus delete-then-insert. *(This was a real bug in this codebase.)*

**Q. Biggest risk in a financial RAG system?**
A confidently wrong number with a plausible-looking citation. Mitigation: verify citations,
extract figures verbatim rather than generating them, compute math in code, and always
expose confidence and source date.

### Encoders (deeper)

**Q. Walk me through what happens to a document from raw text to searchable.**
Parse → chunk (plain Python, no model) → bi-encoder embeds each chunk into a 768-dim vector
→ store vector + text + metadata in one Postgres row, where Postgres also auto-generates the
full-text `tsvector`. Chunking and encoding are separate steps — a common confusion.

**Q. Why is the bi-encoder's ranking "fuzzy"?**
It compresses a passage's entire meaning into one vector **before knowing the question**.
A chunk covering margins, headcount and litigation gets one blurry vector for all three.
The cross-encoder avoids this by attending across query and passage jointly.

**Q. Could you replace the cross-encoder with a bigger bi-encoder?**
It would help, but not close the gap — the limitation is architectural, not capacity. No
matter how large, a bi-encoder still encodes the passage without seeing the query. An
alternative is a late-interaction model (ColBERT), which sits between the two.

### Agentic patterns

**Q. Why route queries instead of running one pipeline for everything?**
Cost and latency. Decomposition plus multi-retrieval adds seconds and tokens; on a
single-fact lookup that's pure waste. Routing costs ~50ms and pays for itself immediately.

**Q. Why decompose compound queries?**
Embedding "beat revenue AND guided margins lower" averages two intents into one vector that
retrieves weakly for both. Atomic sub-queries retrieve cleanly, then you answer over the
merged evidence.

**Q. What happens when your router misclassifies?**
It must **fail safe** — default to the simple path rather than erroring. A misroute costs a
slightly worse answer; a crash costs the whole request. Both our router and decomposer
catch exceptions and fall back to a plain direct query.

**Q. What is Self-RAG?**
The system evaluates its own output and self-corrects: check retrieved chunks for relevance
before generating, and verify citations after generating. If quality thresholds fail, it
re-retrieves or flags low confidence instead of returning a confident guess.

**Q. When would you NOT use an agent?**
When the query is a single lookup, when latency budget is tight, or when you can't evaluate
whether the agent helps. Agents add non-determinism — add them only after you can *measure*
that they improve results.

### Observability

**Q. What do you instrument in a RAG pipeline, and why per-stage?**
Latency per stage (retrieval / rerank / generation), token counts, cost, confidence,
citation verification rate, and refusal rate. Per-stage matters because "it's slow" isn't
actionable — knowing the LLM is 88% of latency tells you to cache or use a smaller model
rather than tune the vector index.

**Q. How do you track cost per query?**
Take real `input_tokens` / `output_tokens` from the API response (never estimate) and
multiply by the model's per-million rates. Log it per query so you can find outliers, set
daily budget alerts, and attribute spend.

**Q. Your p95 latency jumped from 2s to 6s. How do you debug it?**
Look at the per-stage breakdown in the traces. If generation spiked → model/provider or
longer contexts. If retrieval spiked → index bloat or a missing index. If it correlates with
a deploy → check what changed. Without per-stage traces you're guessing.

**Q. Why log every query to a database?**
It's the data source for dashboards, alerts, regression detection, and cost attribution —
and in finance it's a **compliance requirement**: you must reproduce what the system told an
analyst and why.

### Evaluation

**Q. How do you know your RAG system is actually good?**
A labelled golden set plus separate retrieval and generation metrics. Retrieval:
precision@k, recall@k. Generation: faithfulness, answer relevance, citation precision. Then
gate CI on thresholds so regressions can't ship.

**Q. Offline vs online evaluation?**
Offline runs a fixed golden set pre-deploy — repeatable, catches regressions, but limited to
questions you thought of. Online measures real usage (user feedback, thumbs, follow-up rate)
— reflects reality but is slow and noisy. You need both.

**Q. What is RAGAS and what does it measure?**
A RAG evaluation library. Core metrics: **faithfulness** (are answer claims supported by
retrieved context?), **answer relevance** (does it address the question?), **context
precision/recall** (did retrieval surface the right chunks?). It uses an LLM as judge, so
budget for its cost.

**Q. Your golden set has 5 questions. Is that enough?**
No — it catches gross regressions but not subtle quality drift. Grow it to 50–100 covering
each query type and known failure modes, and add every production bug as a new case.

**Q. How do you stop an evaluation set from going stale?**
Sample real production queries periodically, have a human label them, and fold them in.
A golden set that never changes eventually tests a system nobody uses.

### Production / operations

**Q. How would you cut cost by 50% without hurting quality much?**
Measure first. Then: route simple queries to a cheaper model; cache repeated queries; cut
`top_k` if eval shows no quality loss; trim chunk size; use prompt caching for the static
system prompt. Verify each change against the eval gate.

**Q. What breaks first as you scale from 10 to 500 companies?**
Ingestion throughput and index build time before query latency. HNSW build is slow and
memory-hungry. Then metadata filtering becomes critical — you don't want to search all
500 companies for a single-ticker question.

**Q. How do you handle a filing that gets amended or restated?**
Version filings rather than overwriting. Retrieval should prefer the latest, but the audit
trail must show which version an answer used — restatements change historical figures, and
an answer citing superseded numbers is wrong even though it was right when generated.

### Application & product layer

**Q. When should you NOT use an LLM in an AI product?**
When a deterministic method gives an exact answer. Company name → ticker has an
authoritative SEC lookup table, so we search the table; adding a model would cost money,
add latency, and introduce a hallucination path for zero benefit. Good AI engineering is
partly knowing where *not* to put the AI.

**Q. How do you show progress for a long-running AI pipeline?**
Push a progress callback down through the pipeline and batch the expensive stage (we embed
in batches of 32). A spinner can't distinguish "working" from "hung"; a progress bar with
stage names can. Keep one code path — the CLI passes no callback and prints instead.

**Q. Your ingestion takes 60s. How do you keep the UI responsive?**
Short term: batch + report progress so the user sees movement. Properly: move ingestion to
a background worker (Celery/Redis in the spec), return a job id, and poll status — the same
async pattern the spec uses for sector-wide Route C queries.

**Q. What makes an AI demo credible to a domain expert?**
Showing your work. Every answer exposes its sources, quotes the exact supporting text, and
marks each citation verified or not. An analyst won't trust a number they can't trace — and
surfacing a failed verification builds *more* trust than hiding it.

**Q. Why surface metrics inside the product rather than only in a dashboard?**
Latency, cost and refusal rate are product qualities, not just ops data. Putting them where
the user works makes regressions visible immediately, and it forces you to keep the
instrumentation honest.

### Query expansion & fine-tuning

**Q. A query for "margin" misses a company that says "operating margin." How do you fix it?**
Two options at different layers. Query expansion: a dictionary maps "margin" → the specific
line items, injected before search — instant and auditable. Or fine-tune the embedding model
so the vector space already knows those concepts are related. Start with expansion (ships
today, becomes the baseline); fine-tune when precision is measurably too low.

**Q. Why not fine-tune a model to do the synonym expansion itself?**
Wrong tool. A synonym mapping is a known, auditable relationship — a dictionary gives an
exact answer instantly and updates with a one-line edit. Fine-tuning to *perform* expansion
costs training data, compute, and a retrain per change, for no gain. Fine-tune to improve
*understanding*, not to store a lookup table.

**Q. How do you get training data with no labelled queries?**
Bootstrap it: take real chunks and have an LLM write the question each chunk answers, giving
`(query, passage)` positives. Validate a sample by hand. It's synthetic but grounded in real
passages, which is enough to teach domain retrieval.

**Q. What is MultipleNegativesRankingLoss and why is it convenient here?**
A contrastive retrieval loss: in a batch, each query's positive passage is the target and the
other passages are negatives. So you only need positive pairs — no negative mining. Bigger
batches give harder negatives.

**Q. You fine-tuned the embedding model. What must you do before it works in production?**
Re-embed the entire corpus. Fine-tuning produces a new, incompatible vector space — base and
fine-tuned vectors can't be compared, so old embeddings are meaningless. Truncate and
re-ingest. (Dimension is unchanged, so the schema stays.)

**Q. How do you prove the fine-tune actually helped?**
Run the *same* held-out queries through both models and compare retrieval metrics (P@1, P@3,
MRR). Same queries on both isolates the model's effect. No before/after number, no adoption.

**Q. Your fine-tuned model scored *worse*. What are the likely causes?**
Too few or noisy training pairs, too many epochs (overfitting a tiny set), a train/serve
mismatch (e.g. forgetting the query prefix during training), or a test set too small to be
meaningful. Fix the data and the prefix consistency first.

---

## 7. Scenario-based questions

Open-ended, "how would you handle…" questions — the kind an FDE or systems interview asks.
Each answer names the mechanism in *this* project.

**S1. An analyst says the system returned a wrong revenue figure. Walk me through debugging.**
1. Pull the `query_id` from `query_logs` — you have the full trace. 2. Check the citations:
was it verified? If `verified: false`, the model quoted something not in the chunk — a
generation problem. 3. If verified, open the cited chunk — is the *chunk* wrong (bad
parse/table flattening)? 4. Check retrieval: were the right passages even retrieved? Re-run
with `--compare`. The layered guardrails mean you can localize the fault to retrieval,
generation, or parsing rather than guessing.

**S2. p95 latency jumped from 2s to 6s overnight. How do you find the cause?**
`stage_latencies` in `query_logs` breaks every query into retrieval / rerank / generation.
Query the p95 per stage over time. If *generation* spiked, it's the LLM (model change,
longer contexts, provider slowness); if *retrieval* spiked, it's the DB (index bloat, a
missing index after a reload, more chunks). You measure before you guess — that's why
per-stage tracing exists.

**S3. A number is clearly in the 10-K but the system says "not found." Why?**
Most likely the **table-flattening** problem: financial figures live in tables, and the
Phase-1 HTML parser mangles them, so the number exists in the raw file but not in any clean
chunk. Confirm by grepping the raw file in `data/raw/` vs. searching `document_chunks`. Other
suspects: the figure straddled a chunk boundary (mitigated by overlap), or the relevance gate
rejected a borderline chunk. Fix path: a proper table extractor (PyMuPDF/Unstructured) that
converts rows to self-describing text.

**S4. The client wants answers in under 1 second. How?**
Generation is ~85% of latency (per the traces), so attack that first: a smaller/faster model
for simple lookups (the router already classifies them), streaming so the user sees tokens
sooner, and semantic caching of repeated questions. Retrieval is already ~10ms. Don't
optimize what the data says isn't the bottleneck.

**S5. Costs are too high. Where do you cut without hurting quality?**
The traces show cost per query and the priciest queries. Levers: route simple lookups to a
cheaper model (Haiku) instead of Sonnet; cap retrieved chunks (adaptive stopping — stop at 5
if confidence is high); cache repeated queries; prompt-cache the system prompt. Measure
faithfulness after each change so you don't trade away quality blindly.

**S6. Add a new company / a new document type (say, 8-Ks). What changes?**
New company: nothing — type the name in the Ingest tab; resolution + pipeline handle it. New
document type: the schema already has `filing_type`, the fetcher already accepts a form
argument, so it's mostly ingestion config. The harder part is *retrieval nuance* — 8-Ks are
event-driven and short, so you'd likely want type-aware filtering so a routine 8-K doesn't
drown out a 10-K's detailed disclosure.

**S7. The client is worried about hallucinated financial figures. What do you tell them?**
Walk them through the guardrails: the model answers only from retrieved passages; every claim
must carry a citation (enforced by schema, not a request); each citation is verified against
the source text after generation, and failures are surfaced, not hidden; figures are quoted
verbatim, never computed by the LLM; and weak retrieval triggers a refusal rather than a
guess. Then show them a query where it correctly said "not found" (the Netflix case) — a
system that admits ignorance is more trustworthy than one that never does.

**S8. How do you know a code change didn't quietly degrade retrieval quality?**
The golden-set eval (`run_eval.py`) produces a pass/fail gate on answer-correctness, citation
precision, and p95 latency. Wire it into CI so a PR that drops faithfulness below threshold
can't merge. Guardrails you don't test aren't guardrails.

**S9. Scale from 3 companies to 500. What breaks first, and what do you do?**
Ingestion throughput (serial fetch/embed) and Route-C aggregation latency. Fixes: batch/async
ingestion with a task queue (Celery/Redis), daily EDGAR polling, and async job + polling for
sector-wide queries. pgvector is fine to ~1M chunks (500 companies ≈ 200K), so the DB isn't
the first wall — the ingestion pipeline is.

**S10. An analyst asks "which of my portfolio companies mentioned tariffs?" — a cross-company
screen. How does the system handle it, and what are the limits?**
The router classifies it as *aggregation*, decomposition fans it across tickers, results
merge. The limit is latency — screening 500 companies can't finish in 3s, so this becomes an
async job returning a `job_id` to poll (the spec's Route C). Honest answer: the current build
handles the *pattern* but production-scale aggregation needs the async job queue.

---

## 8. Current status

| Milestone | Status |
|---|---|
| A · Ingestion (EDGAR → chunks → pgvector) | ✅ built |
| B · Hybrid retrieval + reranking | ✅ built |
| C · Cited answers via Claude + verification | ✅ built |
| E · Observability (tracing, metrics, eval gate) | ✅ built |
| D · Agentic patterns (routing, decomposition, Self-RAG) | ✅ built |
| Query expansion (cross-vocabulary retrieval) | ✅ built |
| UI · Streamlit analyst interface | ✅ built |
| F · Fine-tuning (embedding model + before/after eval) | ✅ built |

**Project 1 is feature-complete against the spec.** Next: the real-time fraud-detection
MLOps project — this guide will gain an MLOps section once that's implemented.

### Fine-tune result (Milestone F, measured)

Evaluated on 72 held-out queries, base `bge-base-en-v1.5` vs. `models/bge-earnings`:

| model | P@1 | P@3 | P@5 | MRR |
|---|---|---|---|---|
| base (off-the-shelf) | 27.8% | 66.7% | 79.2% | 0.493 |
| fine-tuned | 29.2% | 72.2% | 83.3% | 0.526 |

**P@1 moved +1.4 points — one query out of 72.** McNemar's exact test on the paired
results gives p = 1.00. On P@1 alone this fine-tune is indistinguishable from noise.

**P@1 is the wrong metric for this architecture.** The pipeline retrieves candidates and
lets the cross-encoder reorder them to `top_k=5`. The bi-encoder's job is not to rank
correctly — it is to get the gold chunk into the window the reranker sees. So the
governing metric is recall@k, not P@1.

#### The synthetic result — and why it was misleading

Ranking against only the 72 test passages showed recall@20 going 91.7% → 100.0%, with
6 chunks moving from beyond rank 20 into the window. **That result did not replicate on
the real corpus** and should not be quoted. Ranking 72 passages is a far easier task than
ranking the live index, and the recall@20 headroom was an artifact of the small corpus.

#### The real result — live NFLX corpus

Re-run properly: 37 labelled NFLX queries ranked against **all 158 Netflix chunks actually
in the index**, gold passages matched to live chunks by text (37/37 matched).

| | base | fine-tuned |
|---|---|---|
| P@1 | 37.8% | **43.2%** |
| recall@3 | 64.9% | **81.1%** |
| **recall@5** | **83.8%** | **91.9%** |
| recall@10 | 94.6% | 97.3% |
| recall@20 | 97.3% | 97.3% |

16 queries improved, 5 regressed, 16 unchanged. Mean rank 3.32 → 2.73; median 2 → 2.

**recall@20 is unchanged** — the fine-tune does not pull new chunks into the candidate
pool. The gain is concentrated in **recall@3 and recall@5**, which is the metric that
actually governs this system, because `retrieve_and_rank` passes `top_k=5` to the
reranker. Better bi-encoder ordering also improves RRF fusion, which is rank-based.

The largest gains are exactly the cross-vocabulary, colloquial-money queries the fine-tune
was built for — the Netflix failure class from §2.9:

```
11 → 6   "Did the company make more money in 2025, and by how much?"
 7 → 3   "how much did the company's revenue grow in 2025?"
 6 → 2   "What were the company's total revenues for fiscal year 2025..."
 4 → 1   "What was the net income increase for the year ended December 31, 2025..."
```

Regressions cluster outside that domain (cybersecurity, FX hedging, deferred tax) and are
mostly small — 1 → 2, 4 → 5 — with one real outlier at 1 → 8.

**Decision: adopt.** Justification is "+8.1 points of recall@5, the metric the reranker
actually consumes, concentrated in the query class the fine-tune targeted."

*Caveats:* queries are Haiku-bootstrapped and inherit that model's phrasing habits.
n = 37 for the NFLX slice. The comparison is paired on identical data, so the relative
signal is sound.

*Methodological note worth keeping:* the first version of this analysis quoted the
synthetic recall@20 number and drew the wrong conclusion about **why** the fine-tune
helped. Re-running against the production corpus changed the explanation, not the
decision. Evaluating on a convenient corpus rather than the real one is its own failure
mode.

### The relevance gate — a derived operating point

`MIN_RERANK_SCORE` was originally `0.0` — a round number, never measured. It caused a
false refusal on *"What was the gross margin?"*: the correct Apple gross-margin chunk
ranked **#1** with a cross-encoder score of **-0.002** and was dropped by two thousandths.

Swept against two labelled populations:

| population | best-chunk score range | gate must |
|---|---|---|
| off-topic queries (n=8) | -5.17 … -11.19 | reject |
| in-domain gold chunks | -0.70 … +8.85 | keep |

The distributions are cleanly separable with a ~4.5-point empty band. Every threshold in
`[-5.0, -1.0]` scores 100% on both. Adopted **-3.0** — the midpoint, maximising margin
against either error class. `-5.0` also works but sits 0.17 from the highest off-topic
score, with no safety margin.

Effect on the golden set: **3/5 → 4/5**, with citation precision holding at **100%** and
verified citations *increasing* (risk-factors 3→6, net-sales 1→2) — evidence the looser
gate admitted more genuine context rather than noise.

This is the same lesson as the fraud project's §6.4: **the deployed artifact is a model
plus an operating point**, and the operating point has to be derived from data. Re-derive
it whenever the embedder or reranker changes — the score distribution moves with them.

---

## 9. Build vs. buy — why not a framework or a managed agent?

The first question a reviewer asks is *"why didn't you just use X?"* This section is the
answer. It is not a defence of building from scratch — for most deployments the managed
path is correct.

### 9.1 What Amazon Bedrock Agents + Knowledge Bases already covers

A Bedrock Knowledge Base ships with a surprising amount of this project:

| Milestone here | Bedrock equivalent |
|---|---|
| A · chunking + ingestion | Managed, S3 connector, metadata extraction |
| B · hybrid retrieval | `overrideSearchType: HYBRID` (vector + raw text) |
| B · reranking | Built-in reranker model configuration |
| C · citations | Returned natively via `$output_format_instructions$` |
| C · guardrails | Bedrock Guardrails + contextual grounding |
| D · query decomposition | `QUERY_DECOMPOSITION` orchestration config |

Milestones A–D are broadly available as configuration. **If the requirement is a working
cited-answer system on a deadline, Bedrock Agents is the right call and this codebase is
over-engineering.**

### 9.2 The three things it cannot do

1. **Deterministic citation verification.** Bedrock returns citations and can score
   grounding, but that is the model asserting it cited correctly. [`verify_citations`](src/generate/answer.py)
   does something categorically different: it string-matches each quote against the chunk
   it claims to come from and marks `verified=False` when the quote does not exist. There
   is no hook for that in the managed path. This is the strongest guardrail in the system
   and it is structurally unavailable.

2. **A domain fine-tuned embedding model.** A Knowledge Base requires an embedding model
   from AWS's supported list, chosen at creation time. `./models/bge-earnings` cannot be
   plugged in. That removes Milestone F entirely — the bootstrapped pairs, the training,
   the before/after measurement, the adopt decision.

3. **Diagnosability.** The failure analysis in §2.9 only happened because the ranked
   candidate list was inspectable — it was possible to ask *why* the revenue-recognition
   policy outranked the income statement. Behind a managed `Retrieve` call, retrieval is a
   black box. The observable symptom would have been "the answer is wrong," and the likely
   response would have been prompt-tweaking rather than a fix.

### 9.3 Why not n8n or an agent framework

Different axis entirely. The useful question is **where the complexity lives**:

- **Plumbing-hard** — simple reasoning, but it must read Salesforce, write to Slack,
  trigger on a webhook, retry, schedule, and store credentials. → **n8n.** 400+
  integrations, a visual canvas an ops team can maintain, scheduling and retries free.
  Rebuilding that is weeks of undifferentiated work.
- **Reasoning-hard** — retrieval quality is the whole game, correctness is contested,
  guardrails are domain-specific. → **code.** You cannot unit-test a canvas or diff a node
  graph in a PR.

This project is reasoning-hard, so it is code. Most production systems are both, and the
right shape is usually **n8n at the edges, a service in the middle** — n8n owns triggers,
credentials, and fan-out; the service owns the agent loop and the domain logic.

On the Anthropic side specifically, four options exist and the naming misleads:

| Option | What it is | Fit here |
|---|---|---|
| Messages API manual loop | The raw loop | What this project uses today |
| **Tool Runner** (`client.beta.messages.tool_runner`) | SDK-driven loop over your tools | The true analogue of `Agent(name, instructions, tools)` |
| Managed Agents | Anthropic hosts the loop *and* a sandbox | Overkill — no sandbox needed |
| Claude Agent SDK (`claude-agent-sdk`) | Claude Code as a library — file ops, bash, grep | Wrong tool; this agent never touches a filesystem |

The name collision matters: the "Claude Agent SDK" sounds like the answer and is not.

### 9.4 The position to state

> Bedrock Agents plus a Knowledge Base covers hybrid retrieval, reranking, query
> decomposition, and citations out of the box, and for most deployments that is the
> correct choice. This project builds those layers directly for three reasons:
> deterministic citation verification (no managed hook exists for verifying a quote
> appears verbatim in the cited chunk), a domain fine-tuned embedding model (Knowledge
> Bases require a supported embedding model), and retrieval diagnosability — the failure
> analysis in §2.9 required inspecting the ranked candidate list, which a managed
> retriever does not expose.

The FDE point underneath it: if a customer's problem is solvable by a managed agent plus a
managed knowledge base, they do not need an FDE — they need a solutions architect for two
days. The engagement starts when the managed path was tried and did not hold up. So the
demonstrable skill is not *"I can configure Bedrock"*; it is *"the managed path failed on
this query, here is the diagnosis, here is the fix, here is the measurement."*

---

*See also: [README.md](./README.md) for setup and commands, and
[../project1-rag-spec.md](../project1-rag-spec.md) for the full system specification.*

*Architecture of the continuous-improvement control plane (Indexer / Query Agent /
Trainer / Promoter): [ARCHITECTURE_GUIDE.md](./ARCHITECTURE_GUIDE.md).*
