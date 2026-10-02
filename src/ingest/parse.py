"""
Ingestion step 2: turn a raw filing HTML into clean plain text.

EDGAR filings are large HTML documents full of tables and markup. For Phase 1
we extract readable text with BeautifulSoup. (The spec later upgrades this to
PyMuPDF / Unstructured.io for proper table handling — a good future exercise.)
"""
from bs4 import BeautifulSoup


def html_to_text(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        soup = BeautifulSoup(fh.read(), "lxml")

    # Drop non-content tags.
    for tag in soup(["script", "style"]):
        tag.decompose()

    text = soup.get_text(separator="\n")

    # Collapse whitespace and blank lines.
    lines = (ln.strip() for ln in text.splitlines())
    return "\n".join(ln for ln in lines if ln)
