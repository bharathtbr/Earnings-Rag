"""
Milestone E, part 2 — THE DASHBOARD.

Reads query_logs and prints the numbers you'd otherwise put on a Grafana board:
latency percentiles, cost, quality, and where time is actually spent.

    python -m src.observability.metrics
    python -m src.observability.metrics --days 7
"""
import argparse

from ..db import get_conn


def _scalar(conn, sql, params):
    row = conn.execute(sql, params).fetchone()
    return row[0] if row and row[0] is not None else 0


def report(conn, days: int = 7):
    p = {"days": days}

    total = _scalar(conn, "SELECT count(*) FROM query_logs "
                          "WHERE created_at > now() - (%(days)s || ' days')::interval", p)
    if total == 0:
        print(f"No queries logged in the last {days} day(s). Run some queries first.")
        return

    print(f"\n{'=' * 60}\n  QUERY METRICS — last {days} day(s)\n{'=' * 60}")
    print(f"\nVolume: {total} queries")

    # --- Latency percentiles -------------------------------------------------
    row = conn.execute(
        """
        SELECT percentile_disc(0.50) WITHIN GROUP (ORDER BY latency_ms),
               percentile_disc(0.95) WITHIN GROUP (ORDER BY latency_ms),
               percentile_disc(0.99) WITHIN GROUP (ORDER BY latency_ms),
               max(latency_ms)
        FROM query_logs
        WHERE created_at > now() - (%(days)s || ' days')::interval
        """, p).fetchone()
    print(f"\nLatency   p50 {row[0]} ms | p95 {row[1]} ms | p99 {row[2]} ms | max {row[3]} ms")
    print(f"          target: p95 < 3000 ms  ->  {'PASS' if (row[1] or 0) < 3000 else 'FAIL'}")

    # --- Where the time goes -------------------------------------------------
    stages = conn.execute(
        """
        SELECT key, round(avg(value::text::numeric)) AS avg_ms
        FROM query_logs, jsonb_each(stage_latencies)
        WHERE created_at > now() - (%(days)s || ' days')::interval
        GROUP BY key ORDER BY avg_ms DESC
        """, p).fetchall()
    if stages:
        print("\nTime per stage (avg):")
        for name, ms in stages:
            bar = "#" * min(40, int(ms or 0) // 50)
            print(f"  {name:<12} {str(ms):>6} ms  {bar}")

    # --- Cost ----------------------------------------------------------------
    row = conn.execute(
        """
        SELECT coalesce(sum(cost_usd),0), coalesce(avg(cost_usd),0),
               coalesce(max(cost_usd),0), coalesce(sum(input_tokens),0),
               coalesce(sum(output_tokens),0)
        FROM query_logs
        WHERE created_at > now() - (%(days)s || ' days')::interval
        """, p).fetchone()
    print(f"\nCost      total ${row[0]:.4f} | avg ${row[1]:.4f}/query | max ${row[2]:.4f}")
    print(f"          tokens in {row[3]:,} / out {row[4]:,}")
    print(f"          target: avg < $0.05  ->  {'PASS' if row[1] < 0.05 else 'FAIL'}")

    # --- Quality -------------------------------------------------------------
    row = conn.execute(
        """
        SELECT
          count(*) FILTER (WHERE refused),
          count(*) FILTER (WHERE confidence = 'high'),
          coalesce(sum(citations_total),0),
          coalesce(sum(citations_verified),0)
        FROM query_logs
        WHERE created_at > now() - (%(days)s || ' days')::interval
        """, p).fetchone()
    refused, high_conf, cites, verified = row
    cite_pct = (verified / cites * 100) if cites else 0
    print(f"\nQuality   refusals {refused}/{total} ({refused/total*100:.0f}%)")
    print(f"          high confidence {high_conf}/{total} ({high_conf/total*100:.0f}%)")
    print(f"          citation verification {verified}/{cites} ({cite_pct:.1f}%)")
    print(f"          target: >= 96%  ->  {'PASS' if cite_pct >= 96 else 'FAIL'}")

    # --- Most expensive queries ---------------------------------------------
    rows = conn.execute(
        """
        SELECT round(cost_usd::numeric, 4), latency_ms, left(query_text, 55)
        FROM query_logs
        WHERE created_at > now() - (%(days)s || ' days')::interval
        ORDER BY cost_usd DESC NULLS LAST LIMIT 5
        """, p).fetchall()
    if rows:
        print("\nMost expensive queries:")
        for cost, ms, q in rows:
            print(f"  ${cost}  {ms:>6} ms  {q}")
    print()


def main():
    ap = argparse.ArgumentParser(description="Show query metrics.")
    ap.add_argument("--days", type=int, default=7)
    args = ap.parse_args()
    with get_conn() as conn:
        report(conn, args.days)


if __name__ == "__main__":
    main()
