"""
Milestone F, step 3 — BEFORE vs AFTER.

Fine-tuning is worthless unless you can PROVE it helped. This runs the held-out
test queries against BOTH the base model and the fine-tuned model and reports
retrieval quality, so you get a concrete number: "+X% precision@1".

Method (self-contained, no DB needed):
  * corpus     = all passages in the test set
  * for each test query, the "gold" passage is the chunk it was generated from
  * encode corpus + queries with a model, rank passages by cosine similarity
  * measure: does the gold passage land in the top-k? (precision@k) and MRR

    python -m finetune.evaluate

Comparing the SAME queries on BOTH models isolates the effect of fine-tuning.
"""
import json
import pathlib

from sentence_transformers import SentenceTransformer, util

from src.config import EMBEDDING_MODEL
from src.retrieve.hybrid import QUERY_PREFIX

DATA_DIR = pathlib.Path(__file__).parent / "data"
FINETUNED = pathlib.Path(__file__).parent.parent / "models" / "bge-earnings"


def load_test():
    path = DATA_DIR / "pairs_test.jsonl"
    if not path.exists():
        raise SystemExit("No test data — run generate_pairs then train first.")
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def evaluate_model(name: str, model_path, test) -> dict:
    """Rank the corpus for each query; measure where the gold passage lands."""
    model = SentenceTransformer(str(model_path))

    passages = [t["passage"] for t in test]
    queries = [QUERY_PREFIX + t["query"] for t in test]

    # Passages are the corpus; each query's gold index is its own row.
    p_emb = model.encode(passages, normalize_embeddings=True, convert_to_tensor=True,
                         show_progress_bar=False)
    q_emb = model.encode(queries, normalize_embeddings=True, convert_to_tensor=True,
                        show_progress_bar=False)

    sims = util.cos_sim(q_emb, p_emb)      # [n_queries x n_passages]

    hits1 = hits3 = hits5 = 0
    rr_sum = 0.0
    for i in range(len(test)):
        ranked = sims[i].argsort(descending=True).tolist()   # passage indices, best first
        rank = ranked.index(i) + 1                            # gold passage is index i
        hits1 += rank <= 1
        hits3 += rank <= 3
        hits5 += rank <= 5
        rr_sum += 1.0 / rank

    n = len(test)
    return {
        "name": name,
        "p@1": hits1 / n * 100,
        "p@3": hits3 / n * 100,
        "p@5": hits5 / n * 100,
        "mrr": rr_sum / n,
    }


def main():
    test = load_test()
    print(f"Evaluating on {len(test)} held-out queries...\n")

    results = [evaluate_model("base (off-the-shelf)", EMBEDDING_MODEL, test)]
    if FINETUNED.exists():
        results.append(evaluate_model("fine-tuned", FINETUNED, test))
    else:
        print("(no fine-tuned model yet — run: python -m finetune.train)\n")

    # --- Comparison table ---
    print(f"{'model':<24} {'P@1':>7} {'P@3':>7} {'P@5':>7} {'MRR':>7}")
    print("-" * 56)
    for r in results:
        print(f"{r['name']:<24} {r['p@1']:>6.1f}% {r['p@3']:>6.1f}% "
              f"{r['p@5']:>6.1f}% {r['mrr']:>7.3f}")

    if len(results) == 2:
        base, ft = results
        d1 = ft["p@1"] - base["p@1"]
        print(f"\n  Fine-tuning changed P@1 by {d1:+.1f} points "
              f"and MRR by {ft['mrr'] - base['mrr']:+.3f}")
        print("  (positive = fine-tuning helped; if negative, you likely need more/"
              "cleaner training pairs or more epochs)")


if __name__ == "__main__":
    main()
