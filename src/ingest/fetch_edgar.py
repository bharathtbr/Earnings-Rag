"""
Ingestion step 1: fetch raw filings from SEC EDGAR (free, public).

Two SEC endpoints we use:
  1. company_tickers.json          -> map a ticker (AAPL) to a CIK (SEC company id)
  2. submissions/CIK##########.json -> list a company's recent filings
Then we download the primary HTML document of each filing.

SEC REQUIRES a User-Agent header with your name + email (config.SEC_USER_AGENT)
and rate-limits to ~10 req/sec, so we sleep briefly and stay polite.
"""
import time
import requests

from ..config import SEC_USER_AGENT, DATA_DIR

HEADERS = {"User-Agent": SEC_USER_AGENT}
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


def _get(url: str):
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    time.sleep(0.2)  # be polite to SEC servers
    return resp


def ticker_to_cik(ticker: str) -> str:
    """Return the 10-digit zero-padded CIK for a ticker (e.g. AAPL -> 0000320193)."""
    data = _get(TICKERS_URL).json()
    ticker = ticker.upper()
    for row in data.values():
        if row["ticker"] == ticker:
            return str(row["cik_str"]).zfill(10)
    raise ValueError(f"Ticker {ticker!r} not found in SEC database")


def list_filings(cik: str, form: str, limit: int = 1):
    """List the most recent `form` (e.g. '10-K') filings for a CIK."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    recent = _get(url).json()["filings"]["recent"]
    out = []
    for i, f in enumerate(recent["form"]):
        if f == form:
            out.append({
                "accession": recent["accessionNumber"][i],
                "primary_doc": recent["primaryDocument"][i],
                "filing_date": recent["filingDate"][i],
                "form": f,
            })
            if len(out) >= limit:
                break
    return out


def download_filing(cik: str, ticker: str, filing: dict) -> str:
    """Download the filing's primary HTML doc into data/raw/ and return its path."""
    accession_nodash = filing["accession"].replace("-", "")
    cik_int = int(cik)  # the Archives URL uses the non-padded CIK
    url = (f"https://www.sec.gov/Archives/edgar/data/"
           f"{cik_int}/{accession_nodash}/{filing['primary_doc']}")
    html = _get(url).text
    out = DATA_DIR / f"{ticker}_{filing['form']}_{filing['filing_date']}.html"
    out.write_text(html, encoding="utf-8")
    return str(out)


def fetch(ticker: str, form: str = "10-K", limit: int = 1):
    """Fetch N filings of a type for a ticker. Returns list of filing dicts."""
    cik = ticker_to_cik(ticker)
    filings = list_filings(cik, form, limit)
    if not filings:
        print(f"  no {form} filings found for {ticker}")
    for f in filings:
        f["path"] = download_filing(cik, ticker, f)
        f["cik"] = cik
        f["ticker"] = ticker
        print(f"  downloaded {ticker} {form} {f['filing_date']} -> {f['path']}")
    return filings


if __name__ == "__main__":
    # Run with:  python -m src.ingest.fetch_edgar
    fetch("AAPL", "10-K", 1)
