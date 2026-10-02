"""
Single entry point for the whole project.

    python main.py                 # check -> migrate -> ingest (if empty) -> launch UI
    python main.py --check         # verify environment only, then stop
    python main.py --no-ui         # bootstrap the data but don't launch Streamlit
    python main.py --reingest      # force re-ingestion even if data exists
    python main.py --skip-ingest   # go straight to the UI

Everything it does is driven by config.yaml (what to ingest) and .env (secrets).
"""
import argparse
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
DEFAULTS = {
    "data": {"tickers": ["AAPL"], "filing_type": "10-K",
             "filings_per_ticker": 1, "auto_ingest": True},
    "database": {"auto_migrate": True},
    "ui": {"port": 8501, "headless": False},
}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def _say(ok: bool, msg: str):
    print(f"  {'[OK]  ' if ok else '[FAIL]'} {msg}")


def load_config() -> dict:
    """Read config.yaml, falling back to defaults if it's missing."""
    path = ROOT / "config.yaml"
    if not path.exists():
        print("  [warn] config.yaml not found — using defaults")
        return DEFAULTS
    try:
        import yaml
        cfg = yaml.safe_load(path.read_text()) or {}
    except ImportError:
        print("  [warn] pyyaml not installed — using defaults (pip install pyyaml)")
        return DEFAULTS
    # shallow-merge over defaults so a partial file still works
    return {k: {**v, **(cfg.get(k) or {})} for k, v in DEFAULTS.items()}


# --------------------------------------------------------------------------
# steps
# --------------------------------------------------------------------------
def step_env() -> bool:
    """Are the secrets present?"""
    print("\n[1/4] Environment")
    from src.config import ANTHROPIC_API_KEY, DATABASE_URL, EMBEDDING_MODEL

    if not (ROOT / ".env").exists():
        _say(False, ".env not found — copy .env.example to .env and fill it in")
        return False
    _say(True, ".env found")

    # Show the URL without leaking the password.
    safe = DATABASE_URL
    if "@" in safe and "//" in safe:
        safe = safe.split("//")[0] + "//***@" + safe.split("@", 1)[1]
    _say(True, f"database: {safe}")
    _say(True, f"embedding model: {EMBEDDING_MODEL}")

    if not ANTHROPIC_API_KEY:
        _say(False, "ANTHROPIC_API_KEY not set — retrieval will work, answers won't")
        return False
    _say(True, "ANTHROPIC_API_KEY set")
    return True


def step_database(cfg) -> bool:
    """Can we connect, is pgvector installed, is the schema applied?"""
    print("\n[2/4] Database")
    from src.db import get_conn

    try:
        with get_conn() as conn:
            ext = conn.execute(
                "SELECT extname FROM pg_extension WHERE extname='vector'").fetchone()
            if not ext:
                _say(False, "pgvector extension missing — run as superuser:\n"
                            "         CREATE EXTENSION vector;")
                return False
            _say(True, "connected, pgvector present")

            if cfg["database"]["auto_migrate"]:
                sql = (ROOT / "db" / "schema.sql").read_text()
                conn.execute(sql)          # every statement is CREATE ... IF NOT EXISTS
                _say(True, "schema applied")
        return True
    except Exception as e:
        _say(False, f"cannot connect: {e}")
        print("\n     Check: is Postgres reachable, is DATABASE_URL right, does\n"
              "     pg_hba.conf allow your IP, and is the password URL-encoded (@ -> %40)?")
        return False


def step_data(cfg, force=False, skip=False) -> bool:
    """Ingest filings if the index is empty."""
    print("\n[3/4] Filing index")
    from src.db import get_conn

    with get_conn() as conn:
        (count,) = conn.execute("SELECT count(*) FROM document_chunks").fetchone()

    if skip:
        _say(True, f"skipped (index has {count:,} chunks)")
        return True
    if count and not force:
        _say(True, f"{count:,} chunks already indexed")
        return True
    if not cfg["data"]["auto_ingest"] and not force:
        _say(True, "index empty, auto_ingest disabled — ingest manually")
        return True

    d = cfg["data"]
    tickers = d["tickers"]
    print(f"  ingesting {tickers} ({d['filing_type']}, {d['filings_per_ticker']} each)")
    print("  first run downloads the embedding model (~400MB) — this takes a while\n")

    from src.ingest.run import ingest_ticker          # heavy import, so do it lazily
    for t in tickers:
        try:
            ingest_ticker(t, d["filing_type"], d["filings_per_ticker"])
        except Exception as e:
            _say(False, f"{t} failed: {e}")

    with get_conn() as conn:
        (count,) = conn.execute("SELECT count(*) FROM document_chunks").fetchone()
    _say(count > 0, f"{count:,} chunks indexed")
    return count > 0


def step_ui(cfg):
    """Hand off to Streamlit."""
    print("\n[4/4] Launching UI")
    port = str(cfg["ui"]["port"])
    print(f"  http://localhost:{port}   (Ctrl+C to stop)\n")

    # fileWatcherType=none silences the torchvision warnings that Streamlit's
    # module watcher triggers inside `transformers` (see .streamlit/config.toml).
    cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "ui" / "app.py"),
           "--server.port", port, "--server.fileWatcherType", "none"]
    if cfg["ui"]["headless"]:
        cmd += ["--server.headless", "true"]
    subprocess.run(cmd, cwd=ROOT)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Bootstrap and run the earnings RAG app.")
    ap.add_argument("--check", action="store_true", help="verify environment only")
    ap.add_argument("--no-ui", action="store_true", help="bootstrap but don't launch the UI")
    ap.add_argument("--reingest", action="store_true", help="re-ingest even if data exists")
    ap.add_argument("--skip-ingest", action="store_true", help="go straight to the UI")
    args = ap.parse_args()

    print("=" * 62)
    print("  Earnings Intelligence RAG — startup")
    print("=" * 62)

    cfg = load_config()

    if not step_env():
        sys.exit(1)
    if not step_database(cfg):
        sys.exit(1)
    if args.check:
        print("\nEnvironment looks good.\n")
        return
    if not step_data(cfg, force=args.reingest, skip=args.skip_ingest):
        print("\nNo data indexed — the UI would have nothing to search.\n")
        sys.exit(1)

    if args.no_ui:
        print("\nReady. Start the UI with:  streamlit run ui/app.py\n")
        return
    step_ui(cfg)


if __name__ == "__main__":
    main()
