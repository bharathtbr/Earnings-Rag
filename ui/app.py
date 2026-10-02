"""
Streamlit analyst interface — the demo you can actually click.

    streamlit run ui/app.py      (or: python main.py)

Three screens:
  Ask     — ask a question, get a cited answer with verified sources
  Ingest  — type a company NAME, pick it, and run the full ingestion pipeline
  Metrics — the observability layer, surfaced
"""
import pathlib
import sys

import streamlit as st

# Streamlit puts ui/ on sys.path, not the project root, so add the root ourselves.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src.agent.orchestrator import run_agent          # noqa: E402
from src.db import get_conn                            # noqa: E402
from src.generate.answer import answer_question        # noqa: E402
from src.ingest import resolve                         # noqa: E402
from src.ingest.run import ingest_ticker               # noqa: E402

st.set_page_config(page_title="Earnings Intelligence", page_icon="📊", layout="wide")

CONFIDENCE_STYLE = {
    "high":   ("🟢", "This answer is well supported by the filings."),
    "medium": ("🟡", "Partially supported — read the sources before acting."),
    "low":    ("🔴", "Weakly supported or not found. Verify manually."),
}


@st.cache_data(ttl=60)
def load_corpus():
    """What's actually indexed right now."""
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT ticker, count(*) AS chunks, max(filing_date) AS latest
            FROM document_chunks GROUP BY ticker ORDER BY ticker
            """
        ).fetchall()


# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("Settings")
    try:
        corpus = load_corpus()
    except Exception as e:
        st.error(f"Database unreachable:\n\n{e}")
        st.stop()

    tickers = ["(all companies)"] + [r[0] for r in corpus]
    picked = st.selectbox("Company filter", tickers, disabled=not corpus)
    ticker = None if (not corpus or picked == tickers[0]) else picked

    use_agent = st.toggle(
        "Use agent", value=True,
        help="Routes the query and decomposes compound questions. "
             "Turn off for a single straight retrieval.",
    )
    top_k = st.slider("Passages sent to the model", 3, 10, 5)

    st.divider()
    st.caption("**Indexed filings**")
    if corpus:
        for tkr, chunks, latest in corpus:
            st.caption(f"• **{tkr}** — {chunks:,} chunks (latest {latest})")
    else:
        st.caption("_Nothing yet — use the Ingest tab._")


st.title("📊 Earnings Intelligence")
tab_ask, tab_ingest, tab_metrics = st.tabs(["💬 Ask", "📥 Ingest", "📈 Metrics"])


# --------------------------------------------------------------------------
# TAB 1 — Ask
# --------------------------------------------------------------------------
with tab_ask:
    st.caption(
        "Ask questions across SEC filings. Every answer is grounded in retrieved "
        "passages and each citation is verified against its source text."
    )

    if not corpus:
        st.info("No filings indexed yet. Head to the **Ingest** tab to add a company.")
    else:
        query = st.text_input(
            "Your question",
            placeholder="e.g. What was the gross margin, and how did it change year over year?",
        )
        col_ask, col_hint = st.columns([1, 5])
        ask = col_ask.button("Ask", type="primary", use_container_width=True)
        col_hint.caption("Try: *“Compare Apple and Microsoft gross margins”* to watch the agent decompose it.")

        if ask and query.strip():
            with st.spinner("Retrieving passages and generating a cited answer..."):
                try:
                    with get_conn() as conn:
                        result = (run_agent if use_agent else answer_question)(
                            conn, query, ticker=ticker, top_k=top_k)
                except Exception as e:
                    st.error(f"Something went wrong:\n\n{e}")
                    st.stop()

            icon, note = CONFIDENCE_STYLE.get(result.confidence, ("⚪", ""))
            st.markdown("### Answer")
            st.write(result.answer)
            {"high": st.success, "medium": st.warning, "low": st.error}[result.confidence](
                f"{icon} **Confidence: {result.confidence}** — {note}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Latency", f"{result.latency_ms / 1000:.1f}s")
            c2.metric("Passages used", result.chunks_used)
            verified = sum(1 for c in result.citations if c.verified)
            c3.metric("Citations verified", f"{verified}/{len(result.citations)}")
            c4.metric("Candidates retrieved", result.chunks_retrieved)

            st.markdown("### Sources")
            if not result.citations:
                st.info("No citations returned — the filings likely don't cover this question.")
            else:
                unverified = [c for c in result.citations if not c.verified]
                if unverified:
                    st.warning(
                        f"⚠️ {len(unverified)} citation(s) failed verification — the quoted "
                        "text was not found in the cited passage. Treat those as unsupported."
                    )
                for i, c in enumerate(result.citations, start=1):
                    badge = "✅ verified" if c.verified else "❌ NOT verified"
                    source = f"{c.ticker or '?'} · {c.filing_type or '?'} · {c.filing_date or '?'}"
                    with st.expander(f"[{i}] {source} — {badge}", expanded=c.verified and i == 1):
                        st.markdown(f"> {c.quote}")
                        st.caption(f"chunk_id: {c.chunk_id}")
        elif ask:
            st.warning("Enter a question first.")


# --------------------------------------------------------------------------
# TAB 2 — Ingest  (company name -> filings -> chunks -> embeddings -> pgvector)
# --------------------------------------------------------------------------
with tab_ingest:
    st.caption(
        "Type a company name. We resolve it against SEC's registry, then run the "
        "full pipeline: fetch filing → parse → chunk → embed → store in pgvector."
    )

    c1, c2, c3 = st.columns([3, 1, 1])
    name = c1.text_input("Company name or ticker", placeholder="e.g. Apple, Nvidia, TSLA")
    form = c2.selectbox("Filing type", ["10-K", "10-Q", "8-K"],
                        help="10-K = annual, 10-Q = quarterly, 8-K = material events")
    limit = c3.number_input("How many", 1, 5, 1)

    # --- Step 1: resolve the name to a company ---------------------------
    if name.strip():
        try:
            matches = resolve.search(name, limit=8)
        except Exception as e:
            st.error(f"Could not reach SEC's company registry: {e}")
            matches = []

        if not matches:
            st.warning("No matching company found. Try the ticker directly (e.g. AAPL).")
        else:
            labels = [f"{m['ticker']} — {m['title']}" for m in matches]
            chosen_label = st.radio("Did you mean:", labels, index=0)
            chosen = matches[labels.index(chosen_label)]

            st.info(f"Selected **{chosen['ticker']}** — {chosen['title']}  ·  CIK {chosen['cik']}")

            # --- Step 2: run the pipeline --------------------------------
            if st.button(f"Ingest {limit} {form} filing(s) for {chosen['ticker']}",
                         type="primary"):
                bar = st.progress(0.0, text="Starting...")
                log = st.empty()

                def on_progress(frac, msg):
                    bar.progress(min(frac, 1.0), text=msg)
                    log.caption(msg)

                try:
                    summary = ingest_ticker(chosen["ticker"], form, int(limit),
                                            on_progress=on_progress)
                except Exception as e:
                    st.error(f"Ingestion failed:\n\n{e}")
                    st.stop()

                if summary["chunks"]:
                    st.success(
                        f"✅ Indexed **{summary['ticker']}** — {summary['filings']} filing(s), "
                        f"{summary['chunks']} chunks. Switch to the **Ask** tab to query it."
                    )
                    load_corpus.clear()      # refresh the sidebar corpus list
                else:
                    st.warning(f"No {form} filings found for {chosen['ticker']}.")

    st.divider()
    st.caption(
        "**What happens under the hood:** SEC EDGAR API → download filing HTML → "
        "strip to text → split into 350-word overlapping chunks → embed each with "
        "`bge-base-en-v1.5` (768-dim) → insert into `document_chunks` with both a "
        "vector and a full-text index. Re-ingesting a filing replaces its chunks "
        "rather than duplicating them."
    )


# --------------------------------------------------------------------------
# TAB 3 — Metrics
# --------------------------------------------------------------------------
with tab_metrics:
    st.caption("Every query is traced: latency per stage, tokens, cost and quality.")
    try:
        with get_conn() as conn:
            stats = conn.execute(
                """
                SELECT count(*), round(avg(latency_ms)),
                       round(coalesce(avg(cost_usd), 0)::numeric, 4),
                       count(*) FILTER (WHERE refused)
                FROM query_logs WHERE created_at > now() - interval '7 days'
                """
            ).fetchone()
            recent = conn.execute(
                """
                SELECT left(query_text, 70), confidence, latency_ms, route, created_at
                FROM query_logs ORDER BY created_at DESC LIMIT 15
                """
            ).fetchall()

        if stats and stats[0]:
            a, b, c, d = st.columns(4)
            a.metric("Queries (7d)", stats[0])
            b.metric("Avg latency", f"{int(stats[1] or 0)} ms")
            c.metric("Avg cost", f"${stats[2]}")
            d.metric("Refusals", stats[3])

        if recent:
            st.dataframe(
                [{"query": r[0], "confidence": r[1], "ms": r[2],
                  "route": r[3], "when": r[4].strftime("%Y-%m-%d %H:%M")} for r in recent],
                use_container_width=True, hide_index=True,
            )
        else:
            st.caption("No queries logged yet — ask something in the Ask tab.")
    except Exception as e:
        st.caption(f"Metrics unavailable: {e}")
