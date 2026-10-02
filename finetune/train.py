"""
Milestone F, step 2 — FINE-TUNE THE EMBEDDING MODEL.

We fine-tune BAAI/bge-base-en-v1.5 on our (query, passage) pairs using
MultipleNegativesRankingLoss (MNRL) — the standard loss for retrieval.

HOW MNRL WORKS: in a batch of N pairs, each query's correct passage is its
positive and the OTHER N-1 passages are negatives. The model is pushed to score
its own passage highest. So a bigger batch = harder, more informative negatives.

RESULT: an embedding space tuned to FINANCIAL language, where "margin" queries
land near "operating margin" / "cost of revenues" passages — the cross-vocabulary
problem, solved at the vector level instead of with a synonym dictionary.

    python -m finetune.train --epochs 2 --batch-size 16

⚠️ CPU works but is slow; a GPU is much faster. Start with --n small in
   generate_pairs to keep the first run short.
"""
import argparse
import json
import pathlib

from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

from src.config import EMBEDDING_MODEL
from src.retrieve.hybrid import QUERY_PREFIX   # match the inference-time query prefix

DATA_DIR = pathlib.Path(__file__).parent / "data"
OUT_DIR = pathlib.Path(__file__).parent.parent / "models" / "bge-earnings"


def load_pairs(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def main():
    ap = argparse.ArgumentParser(description="Fine-tune the embedding model.")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--base", default=EMBEDDING_MODEL, help="base model to fine-tune")
    args = ap.parse_args()

    train_path = DATA_DIR / "pairs_train.jsonl"
    if not train_path.exists():
        raise SystemExit("No training data — run: python -m finetune.generate_pairs")

    pairs = load_pairs(train_path)
    print(f"Loaded {len(pairs)} training pairs. Base model: {args.base}")

    # Prefix the QUERY side exactly as we do at inference; leave passages bare.
    examples = [InputExample(texts=[QUERY_PREFIX + p["query"], p["passage"]]) for p in pairs]
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size)

    model = SentenceTransformer(args.base)
    loss = losses.MultipleNegativesRankingLoss(model)
    warmup = int(len(loader) * args.epochs * 0.1)

    print(f"Training {args.epochs} epoch(s), batch={args.batch_size}, warmup={warmup}...")
    model.fit(
        train_objectives=[(loader, loss)],
        epochs=args.epochs,
        warmup_steps=warmup,
        show_progress_bar=True,
        output_path=str(OUT_DIR),
    )
    print(f"\nSaved fine-tuned model to {OUT_DIR}")
    print("Next: python -m finetune.evaluate   (compare it against the base model)")


if __name__ == "__main__":
    main()
