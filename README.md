# Project 1 — Earnings Intelligence RAG

A hands-on build of the system described in [`../project1-rag-spec.md`](../project1-rag-spec.md).
You ask questions in plain English about company SEC filings; the system retrieves
the relevant passages and generates a **cited** answer.

This folder currently implements **Milestone A: Ingestion** (get filings into the
database). Later milestones add retrieval, generation, agents, observability, and
fine-tuning.

---

## Learning roadmap

| Milestone | What you build | What you learn | Status |
|-----------|----------------|----------------|--------|
| **A. Data in** | fetch EDGAR → parse → chunk → embed → store in pgvector | embeddings, chunking, vector DBs | ✅ built |
| **B. Retrieval** | hybrid search (vector + full-text) + RRF + reranking | dense vs sparse, fusion, cross-encoders | ✅ built |
| **C. Answers** | Claude → structured `{answer, citations}` + verification | structured output, grounding | ✅ built |
| **E. Observability** | tracing + metrics dashboard + eval harness | measuring & monitoring RAG | ✅ built |
| **D. Agentic** | routing → decomposition → Self-RAG | agent patterns (spec's core) | ✅ built |
| **F. Fine-tune** | fine-tune the embedding model, A/B vs baseline | train + evaluate a model | ✅ built |

---

## Prerequisites

- **Python 3.10+**
- **Docker Desktop** (to run Postgres + pgvector — easiest way on Windows)
- An **OpenAI API key** (only needed from Milestone C onward)

> No Docker? You can install PostgreSQL + the pgvector extension manually, but
> Docker is far simpler. Ask and I'll give you the manual steps.

---

## Quick start — one command

```powershell
# one-time: install deps and create your .env
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env            # then fill in ANTHROPIC_API_KEY, DATABASE_URL, SEC_USER_AGENT

# then, every time:
python main.py
```

`main.py` does the whole bootstrap and opens the UI:

```
[1/4] Environment    — checks .env, API key, database URL
[2/4] Database       — connects, verifies pgvector, applies db/schema.sql
[3/4] Filing index   — ingests the tickers in config.yaml if the index is empty
[4/4] Launching UI   — http://localhost:8501
```

Useful flags:

```powershell
python main.py --check         # verify environment only, then stop
python main.py --skip-ingest   # straight to the UI
python main.py --reingest      # force re-ingestion
python main.py --no-ui         # bootstrap data only
```

**What to ingest** is controlled by [config.yaml](./config.yaml) — edit the `tickers` list
there rather than passing CLI arguments. Secrets stay in `.env`.

<details>
<summary>Manual setup (if you'd rather run each step yourself)</summary>

```powershell
copy .env.example .env
docker compose up -d              # or point .env at your own Postgres
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.db                  # verify connection + pgvector
```
</details>

---

## Run Milestone A — ingest a filing

```powershell
python -m src.ingest.run AAPL --form 10-K --limit 1
```

What happens, step by step (open the matching file to read how):
1. `fetch_edgar.py` — looks up Apple's CIK, finds its latest 10-K, downloads the HTML to `data/raw/`
2. `parse.py` — strips HTML to plain text
3. `chunk.py` — splits into ~350-word overlapping chunks
4. `embed_store.py` — embeds each chunk (768-dim vector) and inserts rows into `document_chunks`

Then confirm the data landed:

```powershell
python -m src.db
#    Now shows a non-zero row count, e.g. "document_chunks rows: 412"
```

Try a few more companies:

```powershell
python -m src.ingest.run MSFT NVDA --form 10-K --limit 1
```

---

## Look at what you built

Connect to the database and poke around (great for building intuition):

```powershell
docker exec -it earnings-rag-db psql -U rag -d earnings
```

```sql
-- How many chunks per company?
SELECT ticker, count(*) FROM document_chunks GROUP BY ticker;

-- Peek at a chunk
SELECT ticker, left(chunk_text, 200) FROM document_chunks LIMIT 3;

-- A raw keyword (full-text) search — this is the "sparse" half of hybrid retrieval
SELECT ticker, left(chunk_text, 160)
FROM document_chunks
WHERE fts @@ plainto_tsquery('english', 'gross margin')
LIMIT 5;
```

Notice you can already do keyword search. Milestone B adds **vector** (semantic) search
next to it and fuses the two — that's the "hybrid" in the spec.

---

## Run Milestone B — search the index

```powershell
# basic search (hybrid retrieval + cross-encoder reranking)
python -m src.retrieve.run "What was the gross margin?" --ticker AAPL

# see WHY hybrid beats vector-only: prints each retrieval stage side by side
python -m src.retrieve.run "gross margin guidance" --ticker AAPL --compare
```

`--compare` prints four blocks so you can see the pipeline working:
1. **Vector only** — semantic matches
2. **Full-text only** — exact keyword matches
3. **Hybrid (RRF)** — the two fused by rank
4. **Final reranked** — cross-encoder's top 5

Try a query with an exact term (`"EPS"`, a ticker) and one that's pure paraphrase
(`"is profitability shrinking"`) and watch which retrieval method wins each time.

---

## Database maintenance & reset

Three levels — pick the lightest one that solves your problem.

**1. Clear the data, keep the tables** (most common — use this to wipe duplicates):

```sql
TRUNCATE document_chunks, filings, companies, query_logs RESTART IDENTITY CASCADE;
```

**2. Drop and recreate the tables** (use after a schema change):

```powershell
psql $DB -f db/drop.sql
psql $DB -f db/schema.sql
```

**3. Add just the idempotency index** to an existing database:

```sql
-- clear duplicates first, or the unique index will refuse to build
TRUNCATE document_chunks CASCADE;

CREATE UNIQUE INDEX IF NOT EXISTS uq_chunks_filing_index
    ON document_chunks (filing_id, chunk_index);
```

> No `psql` on Windows? Paste the SQL into DBeaver, or run it on the droplet over SSH.

---

## Command reference

Set this once per PowerShell session so the DB commands stay short:

```powershell
$DB = "postgresql://bharath:092121%40Lucky@157.230.10.113:5432/earnings"
```

### Setup

```powershell
copy .env.example .env                 # then fill in real values
python -m venv .venv                   # create virtualenv
.\.venv\Scripts\Activate.ps1           # activate it (do this every session)
pip install -r requirements.txt        # install deps (large — pulls in PyTorch)
```

### Database

```powershell
psql $DB -f db/schema.sql              # create tables + indexes
psql $DB -f db/drop.sql                # drop all project tables
psql $DB                               # interactive SQL shell
python -m src.db                       # connection test + row count
```

### Ingest (Milestone A)

```powershell
python -m src.ingest.run AAPL                             # latest Apple 10-K
python -m src.ingest.run AAPL MSFT NVDA                   # several companies
python -m src.ingest.run AAPL --form 10-Q --limit 2       # last 2 quarterlies
python -m src.ingest.fetch_edgar                          # test the SEC fetch alone
```

### Search (Milestone B)

```powershell
python -m src.retrieve.run "gross margin"                       # search everything
python -m src.retrieve.run "gross margin" --ticker AAPL         # one company
python -m src.retrieve.run "gross margin" --compare             # show every stage
python -m src.retrieve.run "gross margin" --top-k 10            # more results
```

### Ask a question (Milestone C)

```powershell
python -m src.generate.run "What was the gross margin?" --ticker AAPL
python -m src.generate.run "What are the main risk factors?" --ticker AAPL
python -m src.generate.run "Should I buy this stock?"        # tests the advice guardrail
python -m src.generate.run "What is the capital of France?"  # tests the refusal path
```

### Agent (Milestone D — routing + decomposition)

```powershell
python -m src.agent.run "What was Apple's revenue?" --verbose                    # -> direct route
python -m src.agent.run "Compare Apple and Microsoft gross margins" --verbose    # -> comparative
```

`--verbose` shows the route chosen and how a compound query was split.

### Streamlit UI (the clickable demo)

```powershell
streamlit run ui/app.py          # opens http://localhost:8501
```

### Observability & evaluation (Milestone E)

```powershell
python -m src.observability.metrics            # latency / cost / quality dashboard
python -m src.observability.metrics --days 1   # just today
python -m eval.run_eval                        # run the golden-set eval + pass/fail gate
```

### Fine-tune the embedding model (Milestone F)

```powershell
python -m finetune.generate_pairs --n 150     # bootstrap (query, passage) pairs via Claude
python -m finetune.train --epochs 2           # fine-tune bge (CPU slow; GPU faster)
python -m finetune.evaluate                   # before/after precision table
```

To adopt it: set `EMBEDDING_MODEL=./models/bge-earnings` in `.env`, then **re-ingest**
(fine-tuned vectors aren't comparable to base vectors). See [finetune/README.md](finetune/README.md).

### Inspect your data

```sql
SELECT ticker, count(*) FROM document_chunks GROUP BY ticker;   -- chunks per company
SELECT ticker, filing_type, filing_date FROM filings;           -- what's indexed
SELECT left(chunk_text, 200) FROM document_chunks LIMIT 3;      -- peek at chunks

-- confirm no duplicates (should return zero rows)
SELECT filing_id, chunk_index, count(*)
FROM document_chunks GROUP BY 1, 2 HAVING count(*) > 1;
```

---

## File map

```
project1-earnings-rag/
├── docker-compose.yml       # Postgres + pgvector
├── db/schema.sql            # tables + indexes (dense vector + sparse fts)
├── requirements.txt
├── .env.example             # copy to .env
└── src/
    ├── config.py            # settings from .env
    ├── db.py                # connection helper  (python -m src.db)
    ├── ingest/
    │   ├── fetch_edgar.py   # step 1: download filings from SEC
    │   ├── parse.py         # step 2: HTML -> text
    │   ├── chunk.py         # step 3: text -> overlapping chunks
    │   ├── embed_store.py   # steps 4+5: embed + insert into pgvector
    │   └── run.py           # orchestrates 1-5  (python -m src.ingest.run ...)
    ├── retrieve/
    │   ├── hybrid.py        # vector search + full-text search + RRF fusion
    │   ├── rerank.py        # cross-encoder reranking (top 20 -> top 5)
    │   └── run.py           # search CLI      (python -m src.retrieve.run "...")
    ├── generate/
    │   ├── schema.py        # Pydantic Answer/Citation models (the guardrail)
    │   ├── answer.py        # Claude call + citation verification + tracing
    │   └── run.py           # ask CLI         (python -m src.generate.run "...")
    ├── observability/
    │   ├── tracing.py       # per-query trace: latency, tokens, cost -> query_logs
    │   └── metrics.py       # dashboard       (python -m src.observability.metrics)
    └── agent/
        ├── router.py        # Pattern 4: classify direct/comparative/aggregation
        ├── decompose.py     # Pattern 2: split compound queries
        ├── orchestrator.py  # ties routing + decomposition + generation
        └── run.py           # agent CLI       (python -m src.agent.run "...")

eval/
├── golden_set.json         # labelled test questions
└── run_eval.py             # scores retrieval + citations + latency (python -m eval.run_eval)

ui/
└── app.py                  # Streamlit analyst interface  (streamlit run ui/app.py)
```

> 📘 For the full explanation — goal, tech-stack rationale, diagrams, guardrails and
> interview questions — read **[PROJECT_GUIDE.md](./PROJECT_GUIDE.md)**.

---

## Concepts to internalize before moving on

- **Embedding** — text turned into a vector of numbers; similar meaning → nearby vectors.
- **Chunking** — why size and overlap matter for retrieval quality.
- **Dense vs sparse** — vector search finds *meaning*; full-text finds *exact terms*. You now have both stored.
- **pgvector** — one Postgres database holding vectors, text, and metadata together (the spec's key design choice vs a separate vector DB).

When ingestion works and the SQL queries above return sensible rows, you're ready
for **Milestone B: Retrieval**.
