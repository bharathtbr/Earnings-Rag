# Architecture Guide — Continuous Retrieval Improvement

> Companion to [PROJECT_GUIDE.md](./PROJECT_GUIDE.md). That document explains the RAG
> system as built. **This one describes the control plane around it**: the components that
> index, serve, retrain, and promote the two retrieval models.
>
> What this design actually is: **a continuous-training loop**. It is Milestone F of the
> fraud-detection project ([`../project2-fraud-mlops-spec.md`](../project2-fraud-mlops-spec.md))
> arriving early, inside Project 1, with retrieval models instead of a fraud classifier.

---

## 1. Naming — say what these are

By the definition used throughout this project — *an agent uses an LLM to control workflow
execution* — only one of the four components is an agent. The rest are jobs and
controllers. The architecture is the same either way; the naming is what survives scrutiny.

| Component | Kind | Why |
|---|---|---|
| **Indexer** | Pipeline | Fixed sequence: fetch → parse → chunk → embed → store. No LLM decisions. |
| **Query Agent** | **Agent** ✅ | The LLM decides to decompose, re-query, or refuse. Controls its own flow. |
| **Trainer** | Job | Scheduled or triggered batch work with a quality gate. |
| **Promoter** | Controller | A state machine that migrates models and can roll back. |

Calling all four "agents" overstates the design. Calling them Indexer / Query Agent /
Trainer / Promoter describes it accurately and still communicates the same architecture.

---

## 2. Component diagram

```
                         ┌──────────────────────────────────┐
                         │        MODEL REGISTRY            │
                         │  bi_encoder  ·  cross_encoder    │
                         │  status · metrics · op-point     │
                         └──┬────────────────────────┬──────┘
           reads the active │                        │ writes challenger,
           model versions   │                        │ promotes champion
                            │                        │
   ┌──────────────┐   ┌─────▼─────────┐   ┌──────────┴───┐   ┌───────────────┐
   │   INDEXER    │──►│  QUERY AGENT  │──►│   TRAINER    │──►│   PROMOTER    │
   │  (pipeline)  │   │    (agent)    │   │    (job)     │   │ (controller)  │
   │              │   │               │   │              │   │               │
   │ fetch EDGAR  │   │ expand        │   │ harvest      │   │ evaluate vs   │
   │ parse HTML   │   │ hybrid search │   │   feedback   │   │   champion    │
   │ chunk 350/75 │   │ rerank        │   │ mine hard    │   │ run the gate  │
   │ embed        │   │ relevance gate│   │   negatives  │   │ migrate index │
   │ store        │   │ generate      │   │ train bi-enc │   │ re-derive     │
   │              │   │ verify cites  │   │ train cross  │   │   threshold   │
   │              │   │ log trace     │   │ evaluate     │   │ promote/roll  │
   └──────┬───────┘   └───────┬───────┘   └──────▲───────┘   └───────┬───────┘
          │                   │                  │                   │
          │ writes chunks     │ writes traces    │ reads feedback    │ triggers
          │                   │                  │                   │ re-index
          ▼                   ▼                  │                   ▼
   ┌──────────────────────────────────────────────┴───────────────────────────┐
   │  POSTGRES                                                                 │
   │    document_chunks   embedding · embedding_v2 (shadow) · fts             │
   │    query_logs        latency · cost · confidence · citations · refused   │
   │    model_registry    id · type · path · metrics · op_point · status      │
   └───────────────────────────────────────────────────────────────────────────┘

   ─────────────────────────── the loop ───────────────────────────
   Query Agent logs outcomes  →  Trainer harvests them as labels  →
   trains a challenger  →  Promoter gates it  →  promotes or rejects  →
   Indexer re-embeds if the bi-encoder changed  →  Query Agent serves the new model
```

---

## 3. Contracts

The contracts matter more than the implementations — they are what makes this
"four services" or "four modules" as a deployment decision rather than a design one.

| Component | Input | Output | Idempotent |
|---|---|---|---|
| **Indexer** | `(ticker, form, limit, bi_encoder_version)` | chunks written, count | ✅ delete-then-insert per filing |
| **Query Agent** | `(query, ticker?)` | `Answer` + trace row | n/a (read path) |
| **Trainer** | `(model_type, since_date)` | challenger artifact + metrics | ✅ versioned output dir |
| **Promoter** | `(challenger_id)` | `promoted \| rejected \| rolled_back` | **must be** — it mutates the index |

---

## 4. Reuse map

Roughly **70% of this already exists**. The work is adding a control plane around a
working data plane, not rebuilding.

| Component | Reuse as-is | Needs change | Genuinely new |
|---|---|---|---|
| **Indexer** | `ingest/fetch_edgar`, `parse`, `chunk`, `embed_store`, `run` | accept a target embedding column + model version | shadow-column write path |
| **Query Agent** | `retrieve/hybrid`, `rerank`, `expand`; `generate/answer`; `agent/router`, `decompose`, `orchestrator` | read active versions from the registry instead of `.env` | feedback event emission |
| **Trainer** | `finetune/generate_pairs`, `train`, `evaluate` | generalise to two model types | **cross-encoder training**, hard-negative mining, feedback harvesting |
| **Promoter** | `eval/run_eval` **is the gate** | return a structured verdict instead of printing | registry writes, migration, rollback, threshold re-derivation |
| **Shared** | `observability/tracing`, `metrics`, `config`, `db` | — | `model_registry` table |

Both model loaders already follow the same shape — `embed_store.get_model()` reads
`EMBEDDING_MODEL`, `rerank.get_reranker()` reads `RERANK_MODEL`, both lazy singletons.
Pointing either at a fine-tuned artifact is a config change, not a rewrite.

---

## 5. The critical asymmetry

The single most important fact in this design. The two models have completely different
promotion costs, and that drives everything about the Promoter.

| | bi-encoder swap | cross-encoder swap |
|---|---|---|
| Corpus re-embed | **required** (~10 min, 654 chunks) | **none** |
| Vector space | invalidated | untouched |
| Deploy pattern | blue/green shadow column | hot swap (change a path) |
| Rollback | needs old vectors retained | instant config revert |
| Threshold | must **re-validate** (candidate set changed) | must **re-derive** (score function changed) |
| Blast radius | the whole index | ordering only |

So the Promoter is really two controllers behind one interface:

**Cross-encoder promotion — cheap.** Swap `RERANK_MODEL`, re-derive `MIN_RERANK_SCORE`,
run the gate. Rollback is a config revert. Build this first.

**Bi-encoder promotion — a data migration.** Add `embedding_v2 vector(768)`, backfill in
the background while `embedding` still serves traffic, verify, flip the pointer, retain the
old column for one cycle, then drop it. This is **blue/green deployment in miniature** —
the same pattern as the fraud project's Milestone D, one table instead of one endpoint.

> ⚠️ **The threshold must travel with the model.** `MIN_RERANK_SCORE` was derived from the
> score distribution of one specific cross-encoder. A swapped reranker with an inherited
> threshold is a silent regression. The registry stores `{artifact, operating_point,
> metrics}` as one unit — the same rule as the fraud project's §6.4.

---

## 6. Where the feedback comes from

The obvious answer is thumbs up/down in the UI. The better answer: **the system already
generates supervised labels and discards them.**

`verify_citations` runs on every answer. That produces free labels:

| Signal already in `query_logs` | Label |
|---|---|
| Chunk cited **and** quote verified | **hard positive** — genuinely answered the query |
| Chunk retrieved, passed the gate, never cited in a good answer | **hard negative** — plausible but useless |
| Chunk cited but `verified = False` | **poison** — retrieval supplied misleading context |
| `refused = True` on an answerable query | coverage gap → mine for new pairs |
| `confidence = low` with chunks used | weak retrieval → re-label candidate |

Cross-encoder training wants `(query, positive, negative)` triplets, and rows 1–2 produce
them from production traffic with **zero human labelling**. The citation guardrail turns out
to be a label generator.

This is also the honest explanation of why the first bi-encoder fine-tune underdelivered
end to end: it trained on synthetic Haiku pairs that never described a real retrieval
failure.

### The trap — selection bias

You only ever learn about chunks you **retrieved**. Chunks never surfaced never become
positives, so the training set is censored by the current model and each retrain narrows the
aperture. This is exactly the fraud project's §6.3 feedback-loop problem in a different
domain.

**Mitigation:** random exploration — inject a small fraction of random chunks into the
candidate set so the model periodically sees outside its own beam. The fraud project calls
the same device a random-approval slice.

---

## 7. Patterns, named

Only patterns that actually inform a decision here.

| Pattern | Applied to | Why it matters |
|---|---|---|
| **Control plane / data plane** | Query Agent is hot-path and latency-bound; Trainer and Promoter are cold and throughput-bound | Different scaling and failure tolerance. Never put training in the request path. |
| **Champion / challenger with a gate** | Trainer registers, Promoter gates | `eval/run_eval` already *is* the gate — it needs to return a verdict, not print one |
| **Blue/green via shadow column** | bi-encoder migration | Zero-downtime swap with instant rollback |
| **Registry as artifact boundary** | model + operating point + metrics stored as one unit | Prevents the inherited-threshold silent regression |
| **Event-sourced trigger** | `query_logs` is the event log | The Trainer reads history, not live state — replayable, auditable, testable |
| **Idempotent jobs** | Indexer's delete-then-insert per filing | A crashed re-index is safe to re-run |

---

## 8. Registry schema (sketch)

```sql
CREATE TABLE model_registry (
    model_id        TEXT PRIMARY KEY,        -- 'bge-earnings-v2', 'ms-marco-earnings-v1'
    model_type      TEXT NOT NULL,           -- 'bi_encoder' | 'cross_encoder'
    artifact_path   TEXT NOT NULL,
    base_model      TEXT,
    trained_at      TIMESTAMPTZ DEFAULT now(),
    training_pairs  INT,
    eval_metrics    JSONB,                   -- {recall@5, p@1, gate_result, ...}
    operating_point JSONB,                   -- {min_rerank_score: -3.0}  <- travels WITH the model
    status          TEXT NOT NULL,           -- 'challenger'|'champion'|'retired'|'rejected'
    promoted_at     TIMESTAMPTZ,
    retired_at      TIMESTAMPTZ
);
```

One `champion` row per `model_type` at any time. The Query Agent reads those two rows at
startup. Everything else is history.

---

## 9. Risks

1. **Self-training collapse.** Training on labels derived from your own retrieval, then
   retrieving with the retrained model, is a closed loop. Without exploration it converges
   to confident narrowness. The frozen golden set is the only external anchor — **the
   Trainer must never touch it.**
2. **Two models, one gate.** Retraining both at once makes a gate failure unattributable.
   **Promote one model at a time, always.**
3. **Threshold coupling.** The most likely silent bug in the whole design (§5).
4. **Scope.** This is a fifth milestone on a project that is already feature-complete.

---

## 10. Deployment shape — modules, not microservices

For a single-operator system, four deployed services is ceremony that reads as
inexperience. Build **four modules with clean contracts and a CLI each**:

```
python -m src.indexer.run     --ticker NFLX --model-version bge-earnings-v2
python -m src.trainer.run     --model cross_encoder --since 2026-07-01
python -m src.promoter.run    --challenger ms-marco-earnings-v1
```

Same architecture, same diagram, a tenth of the operational cost. The contracts in §3 are
the answer to "would this scale to services?" — they already draw the boundaries.

---

## 11. Build sequence

| # | Step | Why this order |
|---|---|---|
| 1 | Commit the existing system | There is working code and a diagnosis outside version control |
| 2 | **Fine-tune the cross-encoder, measured** | It is the actual bottleneck (see PROJECT_GUIDE §8) and is independent of all the above |
| 3 | Registry table + Promoter, cross-encoder path only | The cheap path — no data migration |
| 4 | Trainer with feedback harvesting from `query_logs` | Real labels replace synthetic ones |
| 5 | Bi-encoder shadow-column migration | The expensive path, last |

Steps 2–3 alone demonstrate the full loop on the cheap path, and every step is
independently shippable.

---

*See also: [PROJECT_GUIDE.md](./PROJECT_GUIDE.md) §8 for the measured fine-tune results and
the derived relevance gate, §9 for the build-vs-buy analysis.*
