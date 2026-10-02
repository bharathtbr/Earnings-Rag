"""
Milestone F, step 1 — BUILD TRAINING DATA.

To fine-tune the embedding model we need (query, relevant_passage) pairs. We don't
have labelled analyst queries, so we BOOTSTRAP them: take real chunks from our
index and ask Claude to write the question each chunk answers.

    chunk  --Claude-->  "What was the company's operating margin?"
    => training pair: (question, chunk)

We only need positives. MultipleNegativesRankingLoss (used in train.py) treats the
OTHER passages in each batch as negatives automatically — so no negative mining.

    python -m finetune.generate_pairs --n 150

Cost: ~N cheap Haiku calls. Output: finetune/data/pairs_train.jsonl + pairs_test.jsonl
"""
import argparse
import json
import pathlib

from anthropic import Anthropic

from src.config import ANTHROPIC_API_KEY
from src.db import get_conn

DATA_DIR = pathlib.Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

GEN_MODEL = "claude-haiku-4-5-20251001"

QGEN_TOOL = {
    "name": "make_questions",
    "description": "Write varied questions an analyst might ask that THIS passage answers.",
    "input_schema": {
        "type": "object",
        "properties": {
            "questions": {
                "type": "array",
                "description": (
                    "2-3 questions this passage answers, in DIFFERENT styles: "
                    "one formal/precise (e.g. 'What was net income for fiscal 2025?'), "
                    "and one casual/colloquial an everyday user would type "
                    "(e.g. 'is the company making money?', 'how big is Netflix?'). "
                    "Colloquial variety is the whole point — it teaches the model to map "
                    "plain-English questions to the right financial passage."
                ),
                "items": {"type": "string"},
            }
        },
        "required": ["questions"],
    },
}


def sample_chunks(n: int):
    """Pull n reasonably-sized chunks at random from the index."""
    with get_conn() as conn:
        return conn.execute(
            """
            SELECT chunk_id, ticker, chunk_text
            FROM document_chunks
            WHERE length(chunk_text) > 400
            ORDER BY random()
            LIMIT %s
            """,
            (n,),
        ).fetchall()


def make_questions(client, passage: str) -> list[str]:
    """Generate 2-3 varied (formal + colloquial) questions this passage answers."""
    try:
        resp = client.messages.create(
            model=GEN_MODEL,
            max_tokens=250,
            tools=[QGEN_TOOL],
            tool_choice={"type": "tool", "name": "make_questions"},
            messages=[{"role": "user",
                       "content": f"Passage from an SEC filing:\n\n{passage[:1500]}"}],
        )
        return next(b.input for b in resp.content if b.type == "tool_use")["questions"]
    except Exception as e:
        print(f"   skip (gen failed): {e}")
        return []


def main():
    ap = argparse.ArgumentParser(description="Generate (query, passage) training pairs.")
    ap.add_argument("--n", type=int, default=150, help="how many chunks to sample")
    ap.add_argument("--test-frac", type=float, default=0.15)
    args = ap.parse_args()

    if not ANTHROPIC_API_KEY:
        raise SystemExit("ANTHROPIC_API_KEY not set — add it to .env")

    rows = sample_chunks(args.n)
    if not rows:
        raise SystemExit("No chunks in the index — ingest some filings first.")

    print(f"Generating questions for {len(rows)} chunks (model={GEN_MODEL})...")
    client = Anthropic(api_key=ANTHROPIC_API_KEY)

    # Split by CHUNK (not by pair) so a passage's questions never straddle
    # train/test — otherwise a test query's answer would already be seen in
    # training, inflating the score. All questions from one chunk go one side.
    cut = int(len(rows) * (1 - args.test_frac))
    train, test = [], []

    for i, (chunk_id, ticker, text) in enumerate(rows, start=1):
        bucket = train if i <= cut else test
        for q in make_questions(client, text):
            bucket.append({"query": q, "chunk_id": chunk_id, "ticker": ticker, "passage": text})
        if i % 20 == 0:
            print(f"  {i}/{len(rows)}")

    _write(DATA_DIR / "pairs_train.jsonl", train)
    _write(DATA_DIR / "pairs_test.jsonl", test)
    print(f"\nWrote {len(train)} train + {len(test)} test pairs "
          f"from {len(rows)} chunks to {DATA_DIR}")


def _write(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
