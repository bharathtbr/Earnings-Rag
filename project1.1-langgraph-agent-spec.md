# Project 1.1: Research Analyst Agent — LangGraph
## Specification Document (FDE Engagement Format)

**Version:** 1.0
**Date:** October 2026
**Builds on:** Project 1 (`project1-earnings-rag/`) — ingestion, hybrid retrieval, reranking, citation verification, eval harness
**Stack:** LangGraph · PostgreSQL + pgvector (+ LangGraph Postgres checkpointer) · Anthropic Claude (Sonnet for answers, Haiku for routing) · FastAPI (SSE streaming) · Streamlit
**Sibling project:** [Project 1.2 — LangChain KPI pipeline](project1.2-langchain-pipeline-spec.md)

---

## 0. How to Read This Spec

This spec is written the way a Forward Deployed Engineer would scope work at a client site. It is not a feature list. Every technical choice traces back to a client problem found during discovery (Section 2). If a feature can't be traced to a pain point, it is out of scope.

The client and people below are **fictional**. They stand in for a realistic engagement so the project produces the materials an FDE delivers in practice: discovery notes, success criteria, a demo script, an ADR and a handoff runbook.

---

## 1. Engagement Brief

| | |
|---|---|
| **Client** | Northwind Capital (fictional), a $4B long/short equity fund |
| **Users** | 6 analysts covering semiconductors and software, plus 1 compliance officer |
| **Executive sponsor** | Head of Research |
| **Status at start** | Project 1 has run as a pilot for 4 weeks. Analysts use it daily for single-company lookups. |
| **Engagement length** | 2 weeks on site (10 working days) + 1 week of remote support |
| **Deployment target** | Client's existing Postgres server and one Linux VM in their data center. No new managed services without a security review (about 6 weeks lead time). |

### 1.1 What the pilot proved

- Analysts trust single-fact answers because every claim cites a verbatim quote that the system checks.
- The relevance gate refuses rather than guesses, and analysts called this the main reason they trust it.

### 1.2 Why there is a second engagement

During the pilot retrospective, the Head of Research said: *"It's great for lookups. It falls over exactly when the question gets interesting."*

---

## 2. Discovery Findings

These came from shadowing 3 analysts for half a day each, reading 2 weeks of `query_logs`, and a 30-minute session with Compliance.

### 2.1 Pain points (with evidence)

| # | Pain point | Evidence | Who raised it |
|---|-----------|----------|---------------|
| P1 | **Compound questions get thin answers.** When one sub-query retrieves badly, the answer silently covers only half the question. | 31% of `comparative` routes in `query_logs` had `confidence=low`, versus 6% for `direct`. | Analysts |
| P2 | **No follow-ups.** "And what about the prior year?" is treated as a brand-new question with no subject. | Analysts retype the full question every time. 1 in 5 queries in the logs are near-duplicates of the previous query. | Analysts |
| P3 | **Compliance needs a human sign-off.** Any answer that goes into a research note sent to PMs must be reviewed. Today that happens over email with screenshots. | Compliance policy CP-12 (fictional): "AI-generated content distributed internally must be reviewed by a named person." | Compliance |
| P4 | **Long questions are a black box.** A 9-second comparative answer shows a spinner with no indication of progress, so analysts assume it's stuck and resubmit. | Duplicate submissions within 15 seconds: 14% of comparative queries. | Analysts |
| P5 | **Bad citations are surfaced but not fixed.** When a quote fails verification, confidence drops, but the system never tries again. | 4.1% of citations unverified on comparative routes. | Head of Research |

### 2.2 Constraints

- **Data residency:** filings and queries must not leave the client network. LangSmith SaaS is **not approved**. Tracing stays in the client's Postgres.
- **No new infrastructure without a security review.** Whatever stores agent state has to be the Postgres server that's already approved.
- **Anthropic API** is approved, because the pilot already used it. No other model vendors.
- **Owner after handoff:** a single internal engineer, strong in Python, new to agents.

### 2.3 Discovery questions to ask (and answers received)

| Question | Answer | Design impact |
|----------|--------|---------------|
| Does every answer need review, or only distributed ones? | Only answers the analyst marks "for distribution". | Human review is **conditional**, not a gate on every query. |
| How long can a review wait? | Up to 1 business day. | Paused agent runs must survive a server restart. That calls for a **durable checkpointer**, not in-memory state. |
| Can the reviewer edit the answer, or only approve/reject? | Edit, approve, or reject with a note. | The resume payload needs three kinds of decision. |
| How far back should follow-ups remember? | The current session is enough. | Conversation memory is scoped to a thread. No long-term memory store. |
| What's the most an analyst will wait for a hard question? | 20 seconds, if they can see progress. | A latency budget plus **streaming of steps**. |

---

## 3. Why LangGraph (Requirement → Feature Map)

The current orchestrator ([orchestrator.py](project1-earnings-rag/src/agent/orchestrator.py)) is plain Python with one branch and one fan-out. That's the right tool for the pilot. The new requirements add **cycles, pauses and persistence**, and those are where hand-written control flow gets expensive.

| Pain point | What the system must do | LangGraph feature | Cost of hand-rolling it |
|-----------|-------------------------|-------------------|-------------------------|
| P1 | Notice weak evidence, rewrite the query, retrieve again, with a bounded number of attempts | **Conditional edges + cycles** | Nested while-loops with counters scattered through the code |
| P1 | Retrieve for every sub-query in parallel, then merge | **`Send` API** (map-reduce fan-out) with a **state reducer** | asyncio gather plus manual merge and dedup |
| P2 | Remember earlier turns in the session | **Checkpointer + `thread_id`** with `add_messages` | A session table, serialization code and load/save on every call |
| P3 | Pause mid-run for up to a day, survive restarts, resume where it stopped | **`interrupt()` + `Command(resume=…)` + `PostgresSaver`** | A hand-built state machine persisted to the DB. This is the hardest part to write by hand. |
| P4 | Show each step as it happens | **`graph.stream(stream_mode="updates")`** | Callback plumbing through every function |
| P5 | Regenerate when citations fail, with feedback about what failed | **Cycle from `verify` back to `generate`** | Another loop with its own counter |

**Decision rule (also used in interviews):** if the flow is a straight line, use plain Python or a LangChain LCEL chain (see Project 1.2). Use LangGraph when the flow has to **loop, pause, or remember**. Project 1.1 does all three.

**Reuse principle:** LangGraph is the *control flow* layer only. The retrieval, reranking, relevance gate and citation verification code from Project 1 is already measured and trusted, so graph nodes **call it** instead of rewriting it. An FDE doesn't throw away validated code to adopt a framework.

---

## 4. Success Criteria (agreed with the sponsor on Day 2)

Baseline = the current plain-Python orchestrator run against the same golden set. The baseline is measured **before** any graph code is written.

| Metric | Baseline (to measure) | Target | How it's measured |
|--------|----------------------|--------|-------------------|
| Low-confidence rate on comparative queries | ~31% (from logs) | **≤ 12%** | Golden set, comparative subset |
| Citation precision (verified / total) | ~95.9% | **≥ 98%** | Eval harness |
| Retrieval-miss recovery rate | 0% (no retry exists) | **≥ 60%** of seeded miss cases recover | New "miss" cases in the golden set (Section 9) |
| Follow-up questions answered correctly | 0% | **≥ 85%** | New multi-turn cases |
| p95 latency, direct route | measure | **≤ baseline + 15%** (the fast path must stay fast) | Eval harness |
| p95 latency, comparative route | measure | **≤ 20 s**, first streamed step **< 1.5 s** | Eval harness + streaming timer |
| Cost per comparative query | measure | **≤ 2× baseline** (retries cost money, and this caps it) | `query_logs.cost_usd` |
| Review round-trip survives a server restart | n/a | **100%** in the restart test | Integration test (Section 9.3) |

---

## 5. Architecture

### 5.1 Graph overview

```
                         START
                           │
                    ┌──────▼───────┐
                    │ contextualize│  rewrite a follow-up into a standalone question (Haiku);
                    └──────┬───────┘  resets per-turn state
                           │
                    ┌──────▼───────┐
                    │    route     │  router.classify()  (existing code)
                    └──┬────────┬──┘
              direct   │        │  comparative / aggregation
                       │  ┌─────▼──────┐
                       │  │ decompose  │  decompose.decompose()  (existing code)
                       │  └─────┬──────┘
                       │        │  Send() one per sub-query  ── parallel fan-out
                    ┌──▼────────▼──┐
          ┌────────►│   retrieve   │  retrieve_and_rank()  (existing) → evidence reducer
          │         └──────┬───────┘
          │         ┌──────▼───────┐
          │         │grade_evidence│  enough good chunks?  (relevance gate, -3.0)
          │         └──┬───┬────┬──┘
          │   too weak │   │ ok │ too weak AND attempts exhausted
          │  ┌─────────▼─┐ │  ┌─▼───────┐
          └──┤rewrite_qry│ │  │ refuse  │──────────────────────┐
             └───────────┘ │  └─────────┘                      │
             (max 2 loops) │                                   │
                    ┌──────▼───────┐                           │
          ┌────────►│   generate   │  forced-tool answer (existing prompt + schema)
          │         └──────┬───────┘                           │
          │         ┌──────▼───────┐                           │
          │         │    verify    │  verify_citations()  (existing)
          │         └──┬────┬───┬──┘                           │
          │ quotes failed │ │   │ all verified / retries used  │
          └─────────────┘   │   │                              │
       (max 1 regen,        │   │ not for distribution         │
        failed quotes fed   │   └──────────────┐               │
        back as feedback)   │ for_distribution │               │
                    ┌───────▼──────┐           │               │
                    │ human_review │ interrupt() — waits hours if needed;
                    └──┬────────┬──┘ state persisted in Postgres
         approve/edit  │        │ reject + note
                       │        └──► rewrite_query (note used as a hint, max 1)
                    ┌──▼───────────▼──┐                        │
                    │    finalize     │◄───────────────────────┘
                    └───────┬─────────┘  log_query(), append AI message to history
                           END
```

### 5.2 State

```python
from typing import Annotated, Literal, TypedDict
from langgraph.graph.message import add_messages

RESET = None  # sentinel: a node returns evidence=RESET to clear it for a new turn

def merge_evidence(old: dict | None, new: dict | None) -> dict:
    """Reducer: union of chunks across parallel retrieve branches, deduped by chunk_id.
    Returning RESET (None) from a node clears it. Without this, evidence would
    accumulate across turns of the same thread."""
    if new is None:
        return {}
    return {**(old or {}), **new}

def sum_metrics(old: dict | None, new: dict | None) -> dict:
    """Reducer: add up tokens/cost/stage-ms from every node, including parallel ones."""
    out = dict(old or {})
    for k, v in (new or {}).items():
        out[k] = out.get(k, 0) + v
    return out

class AgentState(TypedDict, total=False):
    # Conversation (persists across turns in a thread)
    messages: Annotated[list, add_messages]

    # Per-turn inputs
    query: str                      # what the analyst typed
    ticker: str | None
    for_distribution: bool          # analyst ticked "for distribution", which triggers review

    # Per-turn working state (cleared by `contextualize`)
    standalone_query: str           # follow-up rewritten to stand on its own
    route: Literal["direct", "comparative", "aggregation"]
    sub_queries: list[dict]         # [{query, ticker?}]
    evidence: Annotated[dict, merge_evidence]   # {str(chunk_id): chunk_row}
    retrieved_total: int
    retrieval_attempts: int
    generation_attempts: int
    verify_feedback: str | None     # failed quotes passed back to `generate`
    review_hint: str | None         # reviewer's rejection note
    answer: dict | None             # Answer.model_dump()
    review: dict | None             # {decision, reviewer, edited_answer?, note?}
    path: Annotated[list[str], lambda a, b: (a or []) + (b or [])]   # nodes visited, for observability
    metrics: Annotated[dict, sum_metrics]
```

**State design rules (put these in the handoff doc):**
1. **Only serializable data in state.** The existing `Trace` object holds a `perf_counter` and can't be checkpointed. Nodes record into the plain `metrics` dict instead, and `finalize` builds the `query_logs` row from it.
2. **Chunk IDs are string keys.** That way they survive checkpoint serialization unchanged.
3. **Per-turn fields are cleared in `contextualize`.** A merge reducer never forgets on its own, so a thread's second question would otherwise see the first question's evidence. This is the most common LangGraph multi-turn bug.

### 5.3 Nodes

| Node | Calls (existing code where possible) | Reads | Writes | Notes |
|------|--------------------------------------|-------|--------|-------|
| `contextualize` | Haiku (new, about 15 lines) | `messages`, `query` | `standalone_query`, resets `evidence`, counters, `answer`, `review` | Skips the LLM call when `messages` is empty (first turn) |
| `route` | `router.classify()` | `standalone_query` | `route` | Already fails safe to `direct` |
| `decompose` | `decompose.decompose()` | `standalone_query` | `sub_queries` | Already fails safe to `[original]` |
| `retrieve` | `retrieve_and_rank()` | **`Send` payload**: `{query, ticker}` | `evidence` (merged), `retrieved_total`, `metrics` | Runs once per sub-query in parallel. The direct route sends a single payload. |
| `grade_evidence` | pure function | `evidence` | `retrieval_attempts` | Counts chunks with `rerank_score > -3.0` (the **measured** threshold from Project 1, not a new guess) |
| `rewrite_query` | `retrieve/expand.py` + Haiku | `standalone_query`, `review_hint` | new `sub_queries` | Widens synonyms, drops the ticker filter on the 2nd attempt, uses the reviewer's hint when present |
| `generate` | `generate_cited(..., log=False)` | `evidence`, `verify_feedback` | `answer`, `generation_attempts`, `metrics` | On a retry, adds a feedback line to the prompt: *"These quotes were not found verbatim: …"* |
| `verify` | pure function on `answer.citations` | `answer` | `verify_feedback` | Verification already ran inside `generate_cited`. This node only decides where to go next. |
| `human_review` | `interrupt()` | `answer`, `for_distribution` | `review`, possibly `answer` (edited) | See 5.5 |
| `refuse` | `_insufficient_context()` | — | `answer` | Same refusal message the analysts already know |
| `finalize` | `log_query()` | everything | `messages` (AI turn) | The only node with a DB side effect. Runs exactly once per turn. |

### 5.4 Edges (routing functions are pure, so they're unit-testable)

```python
MAX_RETRIEVAL_ATTEMPTS = 2
MAX_GENERATION_ATTEMPTS = 2   # 1 original + 1 regeneration
MIN_GOOD_CHUNKS = 1           # same as Project 1; raise for comparative if eval says so

def after_route(state) -> list[Send] | str:
    if state["route"] == "direct":
        return [Send("retrieve", {"query": state["standalone_query"], "ticker": state.get("ticker")})]
    return "decompose"

def fan_out(state) -> list[Send]:
    return [Send("retrieve", {"query": sq["query"], "ticker": sq.get("ticker") or state.get("ticker")})
            for sq in state["sub_queries"]]

def after_grade(state) -> str:
    good = [c for c in state["evidence"].values() if c["rerank_score"] > MIN_RERANK_SCORE]
    if len(good) >= MIN_GOOD_CHUNKS:
        return "generate"
    if state["retrieval_attempts"] < MAX_RETRIEVAL_ATTEMPTS:
        return "rewrite_query"
    return "refuse"

def after_verify(state) -> str:
    unverified = [c for c in state["answer"]["citations"] if not c["verified"]]
    if unverified and state["generation_attempts"] < MAX_GENERATION_ATTEMPTS:
        return "generate"
    return "human_review" if state.get("for_distribution") else "finalize"

def after_review(state) -> str:
    return "rewrite_query" if state["review"]["decision"] == "reject" else "finalize"
```

**Hard backstop:** compile and invoke with `recursion_limit=25`. The per-loop counters are the real limits. The recursion limit only catches bugs in them.

### 5.5 Human-in-the-loop (P3)

```python
from langgraph.types import interrupt

def human_review(state):
    decision = interrupt({                      # execution pauses here; state goes to Postgres
        "answer": state["answer"],
        "question": state["query"],
        "reason": "marked for distribution",
    })
    # Everything below runs only after resume.
    update = {"review": decision, "path": ["human_review"]}
    if decision["decision"] == "edit":
        update["answer"] = {**state["answer"], "answer": decision["edited_answer"], "edited_by_human": True}
    if decision["decision"] == "reject":
        update["review_hint"] = decision.get("note")
    return update
```

Resuming from the API:

```python
graph.invoke(Command(resume={"decision": "approve", "reviewer": "j.doe"}),
             config={"configurable": {"thread_id": thread_id}})
```

**Gotcha to document:** on resume, LangGraph **re-runs the interrupted node from the top**. Anything before `interrupt()` in that node must be side-effect free. In this design, the only DB write lives in `finalize`, so a resume can't double-log.

**Edited answers keep their citations,** but the UI labels them "edited by <reviewer>", and `query_logs` stores both versions. Compliance asked for that audit trail.

### 5.6 Persistence

- `langgraph-checkpoint-postgres` (`PostgresSaver` for the CLI and eval, `AsyncPostgresSaver` for FastAPI), pointed at the **existing** `DATABASE_URL`. `saver.setup()` creates the checkpoint tables. No new infrastructure, so no security review. That's a constraint from 2.2 met by design.
- `thread_id` = one analyst session. It's created by the API and stored in the Streamlit session.
- **Retention:** a nightly job deletes checkpoints for threads with no activity for 14 days **unless** the thread has a pending review.

---

## 6. API

FastAPI, with Server-Sent Events for streaming.

| Method & path | Purpose | Body / response |
|---------------|---------|-----------------|
| `POST /threads` | Start a session | → `{thread_id}` |
| `POST /threads/{id}/ask` | Ask (or follow up). **Streams** node updates over SSE. | `{query, ticker?, for_distribution?}` → events `{node, summary}` …, then `{status: "done", answer}` or `{status: "awaiting_review", review_id}` |
| `POST /threads/{id}/review` | Reviewer decision; resumes the graph | `{decision: approve\|edit\|reject, reviewer, edited_answer?, note?}` → final answer |
| `GET /threads/{id}` | Conversation + current state (for reloading the UI) | → messages, last answer, pending review? |
| `GET /reviews/pending` | Compliance queue | → list of `{thread_id, question, answer, requested_at}` |

**Implementation note:** listing every interrupted thread straight from checkpoint tables is awkward. When `human_review` is reached, the API writes a row to a small `review_queue` table and deletes it on resume. That's easy for the client engineer to query and to put on a dashboard.

**Stream summaries** are written for analysts, not engineers. `route` → *"Comparing 2 companies"*. `retrieve` → *"Found 7 passages in NVDA 10-K"*. `rewrite_query` → *"Evidence thin, retrying with broader terms"*. This is how P4 gets fixed: progress is visible, so analysts stop resubmitting.

---

## 7. UI Changes (Streamlit)

1. **Chat layout** (`st.chat_message`) instead of a single question box, so follow-ups feel natural (P2).
2. **Live step trace** in `st.status(...)`, fed by the SSE stream (P4).
3. **"For distribution" checkbox** on the ask form (P3).
4. **Reviewer page** (`ui/review.py`): pending queue → answer + citations with verified ✓/✗ → Approve / Edit / Reject + note.
5. Each answer shows the **path taken** (`route → decompose → retrieve×3 → generate → verify → finalize`) behind a collapsed expander. Analysts didn't ask for it, but it built trust in the pilot demo.

---

## 8. Observability

- **Keep `query_logs`** as the system of record. LangSmith is not allowed (2.2).
- Add columns: `thread_id`, `turn_index`, `graph_path` (JSONB list), `retrieval_attempts`, `generation_attempts`, `review_decision`, `reviewer`, `edited_by_human`.
- `finalize` builds the row from `state["metrics"]` (summed tokens, cost and per-node ms), using the existing `estimate_cost()`.
- Extend `observability/metrics.py` with:
  - **Recovery rate:** share of turns with `retrieval_attempts > 1` that ended with confidence ≥ medium
  - **Loop cost:** extra cost from retries, as a % of total
  - **Review stats:** queue depth, median time-to-review, reject rate
- **Optional:** LangSmith or self-hosted Langfuse behind an env flag, **off by default**. Document it as "available if Compliance later approves".

---

## 9. Evaluation & Testing

### 9.1 Golden set extensions (`eval/golden_set.json`)

| New case type | Count | Example | Pass condition |
|---------------|-------|---------|----------------|
| `comparative` | 10 | "Compare NVDA and AMD gross margin in their latest 10-K" | confidence ≥ medium, cites both tickers |
| `retrieval_miss` | 8 | Phrased in slang the first retrieval misses, e.g. "how fat are Apple's margins" | Recovers on a retry: `retrieval_attempts ≥ 2` and answered |
| `multi_turn` | 6 conversations × 2–3 turns | T1 "What was Microsoft's revenue?" → T2 "And the year before?" | T2 cites MSFT and the prior period |
| `should_refuse` (keep) | existing | "What is the capital of France?" | Refuses **without** looping more than 2× (loops must stay bounded) |
| `bad_citation` (seeded) | 4 | A fake model returns one paraphrased quote | `verify` → regenerate → all verified |

### 9.2 Three-way comparison (the evidence for the client)

`eval/run_eval.py --compare` runs every case through:
1. `answer_question()` (single-shot, Project 1 Milestone C)
2. `orchestrator.run_agent()` (plain-Python agent, Milestone D)
3. The LangGraph agent

It prints one table covering the metrics in Section 4. **This table is the main slide of the final demo.** It answers "was the framework worth it?" with numbers instead of opinion.

### 9.3 Tests (`pytest`)

- **Edge functions:** pure functions over a dict, so they need no LLM and no DB. Cover every branch, including counter limits.
- **Nodes:** patch the Anthropic client with canned tool-use responses.
- **Graph compile test:** `graph.get_graph().draw_mermaid()` snapshot. It catches wiring changes in code review and gives a diagram for the docs.
- **Restart test (P3 acceptance):** start the API → ask with `for_distribution=true` → assert `awaiting_review` → **kill and restart the process** → `POST /review approve` → assert the final answer and exactly one `query_logs` row.
- **Multi-turn isolation test:** a thread's 2nd question must not see the 1st question's evidence (guards against the reducer bug in 5.2).

---

## 10. Deployment (Client Environment)

- **Packaging:** one Docker image (API + Streamlit as two processes, or two images if the client prefers). Use `docker-compose.yml` for the VM, with Postgres external (the client's server).
- **Config:** everything stays in `.env`. Add `CHECKPOINT_RETENTION_DAYS`, `MAX_RETRIEVAL_ATTEMPTS`, `MAX_GENERATION_ATTEMPTS`, `REVIEW_REQUIRED_DEFAULT`.
- **Migrations:** `db/migrations/002_agent.sql` (new `query_logs` columns + `review_queue`). The checkpoint tables come from `saver.setup()` at startup.
- **State schema changes:** a deploy that changes `AgentState` can break threads checkpointed under the old shape. Runbook rule: **drain the pending reviews before deploying a state change**, or add new fields as optional only.
- **Versions:** pin `langgraph`, `langgraph-checkpoint-postgres`, `langchain-core` and `anthropic` exactly in `requirements.txt`. LangGraph's APIs have changed between releases, so upgrades are a deliberate, tested task.

---

## 11. Delivery Plan (10 working days)

Show something working at the end of every milestone. An FDE engagement is judged on visible progress.

| Days | Milestone | Deliverable | Demo moment |
|------|-----------|-------------|-------------|
| 1–2 | **Discovery & baseline** | Pain-point table (Section 2) confirmed with the sponsor; baseline numbers from the current orchestrator; golden-set extensions written | "Here's where it fails today, in numbers" |
| 3–4 | **M1: Parity graph** | Linear graph `contextualize → route → decompose → retrieve(Send) → generate → finalize`, no loops yet. Must **match the orchestrator** on the golden set. | Same answers, now shown as a graph diagram |
| 5–6 | **M2: Self-correction** | `grade_evidence` / `rewrite_query` loop + `verify` / `generate` loop, both bounded | A retrieval-miss query recovers live (P1, P5) |
| 7 | **M3: Memory** | `PostgresSaver`, threads, `contextualize`, multi-turn isolation test | "And the year before?" works (P2) |
| 8–9 | **M4: Review + streaming** | `interrupt` / resume, `review_queue`, reviewer page, SSE stream, live step trace | Compliance approves an answer **after a server restart** (P3, P4) |
| 10 | **M5: Measure & hand off** | Three-way eval table, metrics extensions, Docker deploy on the client VM, runbook + ADR | Final readout to the Head of Research |
| +1 wk | Remote support | Fix issues found in the first week of real use | — |

**Parity before features (M1)** is deliberate. If the graph version is worse on day 4, it's a wiring problem, not a model problem, and it's cheap to find at that point.

---

## 12. Demo Script (Final Readout, 20 minutes)

1. **The problem (2 min):** show the baseline table. 31% of comparative answers are low confidence.
2. **Scene 1, P1 (4 min):** "How fat are Apple's margins vs Microsoft's?" The stream shows `retrieve` → *thin* → `rewrite_query` → `retrieve` → answer with verified citations for both.
3. **Scene 2, P2 (3 min):** follow up with "And NVIDIA?" It answers in context.
4. **Scene 3, P3 (5 min):** tick "for distribution" and ask. Switch to the Compliance page and show the pending item. **Restart the server live.** Approve it. The answer arrives.
5. **The numbers (4 min):** three-way comparison table, cost per query, and the fact that direct-route latency didn't regress.
6. **What your team owns now (2 min):** runbook, the dials in `.env`, and how to add a node.

---

## 13. Handoff Package

| Artifact | Contents |
|----------|----------|
| `docs/ADR-001-langgraph.md` | Context (Section 2), decision (Section 3), alternatives (plain Python, LCEL, a LangChain prebuilt agent), consequences |
| `docs/RUNBOOK.md` | Start/stop; find a stuck thread; force-resume or cancel a pending review; tune loop limits; checkpoint cleanup; safe deploy with state changes |
| `docs/GRAPH.md` | Generated Mermaid diagram + node table (5.3) + state rules (5.2) |
| Eval report | Three-way table + the cases that still fail and why |
| Pairing session | The client engineer adds a small node themselves (e.g., a `date_resolver` that turns "last quarter" into a fiscal period) with the FDE watching. **The handoff is done when they can do this without help.** |

---

## 14. Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|-----------|--------|------------|
| Retry loops increase cost or latency | Med | Med | Per-loop counters + `recursion_limit` + a per-turn cost budget check in `grade_evidence` (refuse if the budget is exceeded) + the "≤ 2× cost" success criterion |
| Direct route gets slower because of extra nodes | Med | High (analysts love the fast path) | `contextualize` skips its LLM call on the first turn; the direct route skips `decompose`; the latency gate is in the eval |
| Multi-turn evidence leak (reducer bug) | High if ignored | High (wrong-company citations) | RESET sentinel + dedicated isolation test |
| A state schema change breaks paused threads | Low | Med | Drain-before-deploy rule; additive-only state changes |
| LangGraph version churn | Med | Low | Exact pins; upgrade is a tested task in the runbook |
| Reviewer bottleneck (queue grows) | Med | Med | Queue-depth metric + alert; review stays optional for non-distribution answers |
| Analysts over-trust edited answers | Low | Med | "Edited by" label + both versions stored |

---

## 15. Out of Scope

- **Long-term memory** across sessions (LangGraph `Store`). Discovery said session memory is enough.
- **Free-form ReAct tool selection** by the LLM. A fixed graph with LLM-made *decisions at defined points* is more predictable and passes compliance review more easily. Revisit if the eval shows routing is the bottleneck.
- **Multi-agent / supervisor patterns.** No requirement calls for them.
- **Async Route C (aggregation over 500 tickers)** as a background job. It stays in the original spec's Phase 5.
- **Fine-tuned generation model.** Claude stays the generator. Fine-tuning remains Milestone F's embedding work only.

---

## 16. FDE Interview Talking Points

- *"Why LangGraph and not plain Python?"* The pilot was plain Python, and that was correct. The second engagement added pause-for-a-day-and-survive-a-restart. Durable interrupts are where frameworks earn their cost. I measured a three-way comparison before claiming it was worth it.
- *"How did you keep the agent from looping forever or burning money?"* Per-loop counters with explicit limits, a recursion backstop, a cost budget, and a success criterion that caps cost at 2× baseline.
- *"What broke?"* The multi-turn reducer: evidence from question 1 leaked into question 2. I caught it with an isolation test and fixed it with a reset sentinel.
- *"How did you deal with the client's constraints?"* No SaaS tracing, so I kept tracing in their Postgres. No new infrastructure, so the checkpointer uses the existing DB. Compliance policy is mapped directly to `interrupt()`.
- *"How did you hand it off?"* A runbook, an ADR, and a pairing session where their engineer added a node themselves.

---

*End of Specification Document*
