# Milestone F — Fine-tuning the embedding model

Teach `bge-base` the language of financial filings so retrieval improves — the
deeper fix for cross-vocabulary matching (query "margin" ↔ passage "operating
margin") that the query-expansion dictionary approximates.

## The workflow

```
1. generate_pairs.py   real chunks --Claude--> (question, passage) training data
2. train.py            fine-tune bge with MultipleNegativesRankingLoss
3. evaluate.py         base vs fine-tuned on held-out queries -> the number
4. (adopt)             point EMBEDDING_MODEL at the new model + RE-INGEST
```

## Run it

```powershell
# 1. build training data (needs filings ingested + ANTHROPIC_API_KEY)
python -m finetune.generate_pairs --n 150

# 2. fine-tune (CPU works but is slow; keep --n small for the first run)
python -m finetune.train --epochs 2 --batch-size 16

# 3. prove it helped
python -m finetune.evaluate
```

`evaluate.py` prints a before/after table:

```
model                       P@1     P@3     P@5     MRR
--------------------------------------------------------
base (off-the-shelf)       58.0%   79.0%   88.0%   0.702
fine-tuned                 71.0%   88.0%   94.0%   0.803
```

## ⚠️ Adopting the fine-tuned model requires a RE-INGEST

Fine-tuning creates a **new, incompatible embedding space.** Vectors made by the
base model and the fine-tuned model are not comparable. So after fine-tuning:

1. Point the app at the new model in `.env`:
   ```
   EMBEDDING_MODEL=./models/bge-earnings
   ```
2. **Re-embed every chunk** (old vectors are now meaningless):
   ```powershell
   psql $DB -c "TRUNCATE document_chunks CASCADE;"
   python -m src.ingest.run AAPL MSFT NVDA
   ```

The dimension stays 768, so `db/schema.sql` doesn't change — but the contents must
be regenerated.

## Why this is the "real" fine-tune

- **Bootstrapped labels** — no manual annotation; Claude writes the queries.
- **In-batch negatives** — MNRL uses other passages in the batch as negatives, so
  we only supply positives.
- **Measured** — every change is justified by a before/after number, exactly like
  the model-registry gate in the fraud-detection MLOps project.

This is your first *train + evaluate a model* loop — the bridge from RAG into MLOps.
