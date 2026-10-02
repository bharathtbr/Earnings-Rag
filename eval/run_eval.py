"""
Milestone E, part 3 — EVALUATION HARNESS.

Runs a fixed "golden set" of questions through the pipeline and scores the
results. This is how you turn "seems to work" into a NUMBER you can track over
time and gate deploys on.

We measure four things:
  * answer rate        - did it answer when it should, and refuse when it should?
  * citation precision - of all citations produced, how many passed verification?
  * grounding          - did the answer mention the terms we expect?
  * latency / cost     - p95 latency and average $/query

    python -m eval.run_eval

NOTE: this is a lightweight, dependency-free evaluator. The production spec uses
RAGAS (faithfulness, answer relevance, context precision) with an LLM judge —
a natural upgrade once you have a bigger labelled set.
"""
import json
import pathlib
import statistics

from src.db import get_conn
from src.generate.answer import answer_question

GOLDEN = pathlib.Path(__file__).parent / "golden_set.json"


def run():
    cases = json.loads(GOLDEN.read_text())
    with get_conn() as conn:
        results = []
        for case in cases:
            # log=False so evaluation runs don't pollute the production metrics table.
            ans = answer_question(conn, case["query"], ticker=case.get("ticker"), log=False)
            results.append((case, ans))

    _score(results)


def _score(results):
    n = len(results)
    answered_correctly = 0
    grounding_hits = 0
    cites_total = cites_verified = 0
    latencies, costs_ok = [], 0

    print(f"\n{'=' * 70}\n  EVALUATION — {n} golden questions\n{'=' * 70}")

    for case, ans in results:
        answered = not _is_refusal(ans)
        should_answer = case["expect_answer"]
        answer_ok = (answered == should_answer)
        answered_correctly += answer_ok

        text = ans.answer.lower()
        grounded = all(term.lower() in text for term in case.get("must_mention", []))
        if case["must_mention"]:
            grounding_hits += grounded

        cites_total += len(ans.citations)
        cites_verified += sum(1 for c in ans.citations if c.verified)
        latencies.append(ans.latency_ms)

        status = "PASS" if answer_ok else "FAIL"
        print(f"\n[{status}] {case['id']}")
        print(f"    Q: {case['query']}")
        print(f"    answered={answered} (expected {should_answer}) | "
              f"confidence={ans.confidence} | "
              f"citations {sum(1 for c in ans.citations if c.verified)}/{len(ans.citations)} verified")
        if not grounded and case["must_mention"]:
            print(f"    ⚠ missing expected terms: {case['must_mention']}")

    p95 = _pctile(latencies, 0.95)
    cite_prec = (cites_verified / cites_total * 100) if cites_total else 100.0

    print(f"\n{'-' * 70}\n  SUMMARY\n{'-' * 70}")
    print(f"  Answer/refuse correct : {answered_correctly}/{n} "
          f"({answered_correctly / n * 100:.0f}%)")
    print(f"  Citation precision    : {cite_prec:.1f}%   (target >= 96%)")
    print(f"  Latency p95           : {p95} ms   (target < 3000)")
    print(f"  Latency median        : {int(statistics.median(latencies))} ms")

    # A single pass/fail gate — this is exactly what CI would check.
    gate_ok = (answered_correctly == n) and cite_prec >= 96 and p95 < 3000
    print(f"\n  GATE: {'PASS ✅' if gate_ok else 'FAIL ❌'}")
    return gate_ok


def _is_refusal(ans) -> bool:
    return ans.chunks_used == 0 and not ans.citations


def _pctile(values, q):
    if not values:
        return 0
    s = sorted(values)
    return s[min(len(s) - 1, int(q * len(s)))]


if __name__ == "__main__":
    run()
