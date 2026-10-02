"""
Pydantic models for the answer.

WHY THIS MATTERS: this schema is a GUARDRAIL, not just typing sugar. By forcing
Claude to fill in this exact structure, "please cite your sources" stops being a
polite request the model may ignore and becomes a *structural requirement* -- an
answer without citations literally cannot be produced.
"""
from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """One piece of evidence supporting a claim in the answer."""

    chunk_id: int = Field(description="ID of the chunk this claim came from")
    quote: str = Field(description="Verbatim text copied from that chunk")

    # Filled in by OUR code after generation -- never by the model.
    verified: bool = False
    # Metadata we attach from the DB row so the UI can show provenance.
    ticker: str | None = None
    filing_type: str | None = None
    filing_date: str | None = None


class Answer(BaseModel):
    """The full response returned to the analyst."""

    answer: str = Field(description="The answer, grounded only in the passages")
    citations: list[Citation] = Field(default_factory=list)
    confidence: Literal["high", "medium", "low"] = "low"

    # Diagnostics for observability (Milestone E will log these).
    chunks_retrieved: int = 0
    chunks_used: int = 0
    latency_ms: int = 0

    def unverified_citations(self) -> list[Citation]:
        return [c for c in self.citations if not c.verified]
