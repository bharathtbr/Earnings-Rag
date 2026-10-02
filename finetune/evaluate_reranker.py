"""
Milestone F, step 5 — MEASURE THE RERANKER, IN ITS REAL PIPELINE POSITION.

Unlike evaluate.py (which ranks a synthetic corpus), this feeds the reranker the
EXACT candidate set production gives it: hybrid_search -> 20 candidates. That is
the only measurement that predicts end-to-end behaviour.

THREE-WAY comparison, because "tuned beats base" is not the only question worth
asking:

    no rerank   - RRF fusion order, straight from hybrid_search
    base CE     - cross-encoder/ms-marco-MiniLM-L-6-v2  (current champion)
    tuned CE    - models/ms-marco-earnings              (challenger)

If base CE scores BELOW no-rerank, the off-the-shelf reranker is actively harming
retrieval and the honest fix is to remove or retrain it — which is exactly what
tracing 'How is Netflix making money?' suggested.

It also derives the new MIN_RERANK_SCORE. A fine-tuned cross-encoder has a
different score distribution, so the champion's operating point does NOT carry
over. See ARCHITECTURE_GUIDE.md section 5.

    python -m finetune.evaluate_reranker
"""
import json
import pathlib

from sentence_transformers import CrossEncoder

# base reranker is pinned below, not read from config
from src.db import get_conn
from src.retrieve import hybrid

DATA_DIR = pathlib.Path(__file__).parent / "data"
TUNED = pathlib.Path(__file__).parent.parent / "models" / "ms-marco-earnings"
BASE_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # pin the literal: .env now points at the tuned model

# Must be REFUSED. Used to place the new relevance gate.
OFF_TOPIC = [
    ("What is the capital of France?", "AAPL"),
    ("Should I buy this stock?", "AAPL"),
    ("What is the weather in London tomorrow?", "AAPL"),
    ("How do I make sourdough bread?", "MSFT"),
    ("What is your price target for this stock?", "NVDA"),
    ("purple monkey dishwasher", "NFLX"),
    ("Will the stock go up next quarter?", "AAPL"),
    ("What was Tesla's battery production?", "AAPL"),
]


def metrics(ranks, n):
    return {
        "p@1": sum(r == 1 for r in ranks) / n * 100,
        "r@3": sum(r <= 3 for r in ranks) / n * 100,
        "r@5": sum(r <= 5 for r in ranks) / n * 100,
        "mrr": sum(1.0 / r for r in ranks) / n,
    }


def main():
    test_path = DATA_DIR / "pairs_test.jsonl"
    if not test_path.exists():
        raise SystemExit("No test data — run generate_pairs first.")
    if not TUNED.exists():
        raise SystemExit("No tuned reranker — run: python -m finetune.train_reranker")

    with open(test_path, encoding="utf-8") as fh:
        test = [json.loads(line) for line in fh]

    print(f"Loading candidates from the live pipeline for {len(test)} test queries...")

    cases = []           # (query, candidate_texts, gold_index_in_candidates)
    with get_conn() as conn:
        for t in test:
            cands = hybrid.hybrid_search(conn, t["query"], ticker=t.get("ticker"))
            texts = [c["chunk_text"] for c in cands]
            if t["passage"] in texts:
                cases.append((t["query"], texts, texts.index(t["passage"])))

        off_cands = []
        for q, tk in OFF_TOPIC:
            c = hybrid.hybrid_search(conn, q, ticker=tk)
            off_cands.append((q, [x["chunk_text"] for x in c]))

    n = len(cases)
    print(f"gold chunk present in the candidate set for {n}/{len(test)} queries")
    print("(the reranker can only be judged on those — it cannot recover what "
          "retrieval never returned)\n")
    if not n:
        raise SystemExit("No measurable cases.")

    # --- no rerank: RRF order as-is ---
    rrf_ranks = [gold + 1 for _, _, gold in cases]

    # --- the two cross-encoders ---
    results, gold_scores = {}, {}
    for tag, path in [("base CE ", BASE_RERANKER), ("tuned CE", str(TUNED))]:
        ce = CrossEncoder(path)
        ranks, gscores = [], []
        for q, texts, gold in cases:
            scores = ce.predict([(q, t) for t in texts])
            order = sorted(range(len(texts)), key=lambda i: scores[i], reverse=True)
            ranks.append(order.index(gold) + 1)
            gscores.append(float(scores[gold]))
        results[tag] = ranks
        gold_scores[tag] = gscores

        # off-topic: best score the gate must reject
        offs = []
        for q, texts in off_cands:
            s = ce.predict([(q, t) for t in texts])
            offs.append(float(max(s)))
        gold_scores[tag + "_off"] = offs

    # ---------------- report ----------------
    print(f"{'ranker':<10} {'P@1':>7} {'R@3':>7} {'R@5':>7} {'MRR':>7}")
    print("-" * 44)
    for tag, ranks in [("no rerank", rrf_ranks), ("base CE ", results["base CE "]),
                       ("tuned CE", results["tuned CE"])]:
        m = metrics(ranks, n)
        print(f"{tag:<10} {m['p@1']:>6.1f}% {m['r@3']:>6.1f}% "
              f"{m['r@5']:>6.1f}% {m['mrr']:>7.3f}")

    b, t = metrics(results["base CE "], n), metrics(results["tuned CE"], n)
    r = metrics(rrf_ranks, n)
    print(f"\n  tuned vs base      : P@1 {t['p@1'] - b['p@1']:+.1f}pp   "
          f"MRR {t['mrr'] - b['mrr']:+.3f}")
    print(f"  base vs no-rerank  : P@1 {b['p@1'] - r['p@1']:+.1f}pp   "
          f"MRR {b['mrr'] - r['mrr']:+.3f}"
          f"{'   <-- reranker is HURTING retrieval' if b['mrr'] < r['mrr'] else ''}")
    print(f"  tuned vs no-rerank : P@1 {t['p@1'] - r['p@1']:+.1f}pp   "
          f"MRR {t['mrr'] - r['mrr']:+.3f}")

    # ---------------- operating point ----------------
    print(f"\n{'=' * 60}\n  NEW RELEVANCE GATE (score distributions differ per model)\n{'=' * 60}")
    for tag in ("base CE ", "tuned CE"):
        g = sorted(gold_scores[tag])
        off = sorted(gold_scores[tag + "_off"], reverse=True)
        lo_gold, hi_off = g[0], off[0]
        print(f"\n{tag}")
        print(f"  in-domain gold : min={g[0]:+.3f}  p10={g[len(g)//10]:+.3f}  "
              f"median={g[len(g)//2]:+.3f}  max={g[-1]:+.3f}")
        print(f"  off-topic best : max={off[0]:+.3f}  min={off[-1]:+.3f}")
        if hi_off < lo_gold:
            mid = (hi_off + lo_gold) / 2
            print(f"  SEPARABLE — empty band [{hi_off:+.3f}, {lo_gold:+.3f}]"
                  f"  ->  MIN_RERANK_SCORE = {mid:+.2f}")
        else:
            print(f"  OVERLAP of {lo_gold - hi_off:+.3f} — no clean threshold; "
                  f"pick by cost, not by separation")


if __name__ == "__main__":
    main()
