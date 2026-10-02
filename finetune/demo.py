"""
A tiny, self-contained demo of WHY fine-tuning helps retrieval.

It ranks a small Netflix-style corpus for a query with the BASE model, fine-tunes
on a handful of financial (question, passage) pairs, then ranks again — so you can
SEE the relevant chunks move up and the lexical trap move down.

    python -m finetune.demo

No database, no API key, no downloaded data needed. Uses the embedding model you
already have cached, so the only slow part is a few seconds of CPU training.

⚠️ This is a MINIMAL illustration — the effect looks large because the dataset is
   tiny and pointed. Real, measured gains (finetune/evaluate.py, held-out data)
   are smaller. The point here is to build intuition, not to benchmark.
"""
from sentence_transformers import InputExample, SentenceTransformer, losses, util
from torch.utils.data import DataLoader

from src.config import EMBEDDING_MODEL
from src.retrieve.hybrid import QUERY_PREFIX

# --- A tiny Netflix-style corpus (note: NO "gross margin" exists here) --------
CORPUS = [
    "Operating margin was 27% for fiscal 2025, up from 21%, as revenue growth "
    "outpaced the growth in cost of revenues.",                                 # 0 real answer
    "Cost of revenues increased to $19,715 million, driven by content amortization.",  # 1
    "We had approximately 14,000 full-time employees as of December 31, 2025.",  # 2
    "Net income increased $2,270 million compared to the prior year.",           # 3 real answer
    "We are committed to profitable growth and offer profit-sharing to employees.",  # 4 lexical trap
    "Streaming revenues grew 15% year over year to $39.0 billion.",              # 5
]

# --- Training pairs: teach the model FINANCIAL meaning -------------------------
# Note the wording differs from the test query below, so we're testing that it
# GENERALIZES, not just memorizes.
TRAIN = [
    ("What was the operating margin?", CORPUS[0]),
    ("What were the company's cost of revenues?", CORPUS[1]),
    ("What was net income for the year?", CORPUS[3]),
    ("What was the bottom-line result?", CORPUS[3]),
    ("How strong is the company's profitability?", CORPUS[0]),
    ("What is the profit picture and margin?", CORPUS[0]),
    ("How much revenue did streaming generate?", CORPUS[5]),
    ("How large is the workforce?", CORPUS[2]),
]

# --- Test query: shares NO words with the correct answers ---------------------
TEST_QUERY = "Is Netflix actually making money?"


def rank(model, query, top=4):
    q = model.encode(QUERY_PREFIX + query, normalize_embeddings=True, convert_to_tensor=True)
    docs = model.encode(CORPUS, normalize_embeddings=True, convert_to_tensor=True)
    sims = util.cos_sim(q, docs)[0]
    order = sims.argsort(descending=True).tolist()
    print(f"\n  Query: {query!r}")
    for r, idx in enumerate(order[:top], start=1):
        tag = "  <- real answer" if idx in (0, 3) else (
              "  <- lexical trap ('profit')" if idx == 4 else "")
        print(f"    {r}. [{sims[idx]:.3f}] {CORPUS[idx][:70]}...{tag}")


def main():
    print("=" * 72)
    print("  FINE-TUNING DEMO — watch the ranking change")
    print("=" * 72)

    model = SentenceTransformer(EMBEDDING_MODEL)

    print("\n--- BEFORE fine-tuning (base model) ---")
    rank(model, TEST_QUERY)

    print("\n  training on 8 financial pairs (a few seconds)...")
    examples = [InputExample(texts=[QUERY_PREFIX + q, p]) for q, p in TRAIN]
    loader = DataLoader(examples, shuffle=True, batch_size=4)
    loss = losses.MultipleNegativesRankingLoss(model)
    model.fit(train_objectives=[(loader, loss)], epochs=5,
              warmup_steps=2, show_progress_bar=False)

    print("\n--- AFTER fine-tuning ---")
    rank(model, TEST_QUERY)

    print("\n" + "=" * 72)
    print("  What to notice:")
    print("  - the operating-margin / net-income chunks should rise toward the top")
    print("  - the 'profit-sharing' lexical trap should fall")
    print("  - the model learned FINANCIAL meaning, not word overlap")
    print("  (tiny dataset = exaggerated effect; use evaluate.py for real numbers)")
    print("=" * 72)


if __name__ == "__main__":
    main()
