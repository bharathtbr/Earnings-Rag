"""Central config. Reads from .env so secrets never live in code."""
import os
import pathlib
from dotenv import load_dotenv

load_dotenv()

# --- Database ---
# NOTE: real credentials belong in .env, not here. This fallback points at the droplet.
# The '@' in a password must be percent-encoded as %40 (092121@Lucky -> 092121%40Lucky).
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql:///earnings")

# --- SEC EDGAR ---
SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "Example Learner learner@example.com")

# --- Models ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5")
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
# MUST match the vector(...) size in db/schema.sql and the embedding model.
VECTOR_DIM = 768

# --- Anthropic / Claude (generation, Milestone C) ---
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5")

# --- Where raw downloaded filings are stored ---
DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)
