"""
Milestone F, step 4 — FINE-TUNE THE CROSS-ENCODER.

WHY THIS EXISTS. The bi-encoder fine-tune (train.py) worked: on the live NFLX
corpus it lifted recall@5 from 83.8% to 91.9%. But end-to-end answers barely
improved, and tracing 'How is Netflix making money?' showed why:

    vector arm  -> rank 2 = "Net income $10,981,201 ..."      (the answer)
                   rank 3 = "revenues are recognized ratably" (also good)
    rerank      -> both DROPPED out of the top 5; the reranker promoted
                   employee-culture prose and an equity-settlement table

`cross-encoder/ms-marco-MiniLM-L-6-v2` is a general WEB-SEARCH reranker. It was
trained on MS MARCO prose and has no notion of financial statements, so on
colloquial finance queries it systematically prefers narrative text over tables.
It has the FINAL word on ordering, so it can undo everything the bi-encoder got
right. That makes it the real bottleneck.

TRAINING DATA — hard negatives, mined from the LIVE index.

    positive = the chunk each query was generated from (from generate_pairs)
    negative = chunks that hybrid_search ranks HIGHLY but are NOT the gold chunk

Random negatives are useless here: the model already separates a revenue passage
from a headcount passage. The examples worth training on are the ones it gets
wrong today — chunks that look relevant to the current pipeline but aren't.

    python -m finetune.train_reranker --negatives 3 --epochs 1

Mining hits the database, so results are cached to finetune/data/reranker_train.jsonl.
Re-runs reuse the cache unless you pass --remine.
"""
import argparse
import json
import pathlib

from sentence_transformers import CrossEncoder, InputExample
from torch.utils.data import DataLoader

from src.config import RERANK_MODEL
from src.db import get_conn
from src.retrieve import hybrid

DATA_DIR = pathlib.Path(__file__).parent / "data"
CACHE = DATA_DIR / "reranker_train.jsonl"
OUT_DIR = pathlib.Path(__file__).parent.parent / "models" / "ms-marco-earnings"


def mine(n_negatives: int, limit: int | None) -> list[dict]:
    """Build (query, passage, label) rows with hard negatives from live retrieval."""
    train_path = DATA_DIR / "pairs_train.jsonl"
    if not train_path.exists():
        raise SystemExit("No training pairs — run: python -m finetune.generate_pairs")

    with open(train_path, encoding="utf-8") as fh:
        pairs = [json.loads(line) for line in fh]
    if limit:
        pairs = pairs[:limit]

    print(f"Mining hard negatives for {len(pairs)} queries (hits the DB)...")
    rows, skipped = [], 0

    with get_conn() as conn:
        for i, p in enumerate(pairs, start=1):
            gold = p["passage"]
            cands = hybrid.hybrid_search(conn, p["query"], ticker=p.get("ticker"))

            # Hard negatives: top-ranked candidates that are NOT the gold chunk.
            negs = [c["chunk_text"] for c in cands if c["chunk_text"] != gold][:n_negatives]
            if not negs:
                skipped += 1
                continue

            rows.append({"query": p["query"], "passage": gold, "label": 1.0})
            for neg in negs:
                rows.append({"query": p["query"], "passage": neg, "label": 0.0})

            if i % 50 == 0:
                print(f"  {i}/{len(pairs)}")

    print(f"Mined {len(rows)} examples "
          f"({sum(1 for r in rows if r['label'] == 1.0)} pos / "
          f"{sum(1 for r in rows if r['label'] == 0.0)} neg), skipped {skipped}")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Fine-tune the cross-encoder reranker.")
    ap.add_argument("--negatives", type=int, default=3, help="hard negatives per query")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="cap training queries")
    ap.add_argument("--remine", action="store_true", help="ignore the cached mine")
    args = ap.parse_args()

    if CACHE.exists() and not args.remine:
        with open(CACHE, encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh]
        print(f"Using cached mine: {len(rows)} examples ({CACHE}). --remine to rebuild.")
    else:
        rows = mine(args.negatives, args.limit)
        with open(CACHE, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        print(f"Cached to {CACHE}")

    examples = [InputExample(texts=[r["query"], r["passage"]], label=r["label"])
                for r in rows]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)

    # num_labels=1 -> a single relevance score per pair, trained with BCE.
    model = CrossEncoder(RERANK_MODEL, num_labels=1)
    warmup = int(len(loader) * args.epochs * 0.1)

    print(f"\nTraining from {RERANK_MODEL}")
    print(f"  {len(examples)} examples | {args.epochs} epoch(s) | "
          f"batch={args.batch_size} | warmup={warmup}\n")
    model.fit(train_dataloader=loader, epochs=args.epochs, warmup_steps=warmup)

    OUT_DIR.parent.mkdir(exist_ok=True)
    model.save(str(OUT_DIR))
    print(f"\nSaved to {OUT_DIR}")
    print("Next: python -m finetune.evaluate_reranker   (base vs tuned, in-pipeline)")


if __name__ == "__main__":
    main()
