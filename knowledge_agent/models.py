"""Define the document, evidence, and answer contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from knowledge_agent.quotations import SpanReference


class SourceLocation(BaseModel):
    """Identify a physical page, paragraph range, table row, or line range."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    kind: Literal["page", "paragraph", "table", "lines"]
    page: int | None = None
    start: int = 1
    end: int = 1
    table: int | None = None
    heading: str = ""

    def label(self) -> str:
        """Return a human-readable source position."""
        if self.kind == "page":
            return f"第 {self.page} 页"
        span = str(self.start) if self.start == self.end else f"{self.start}–{self.end}"
        if self.kind == "table":
            return f"表 {self.table}，第 {span} 行"
        unit = "段" if self.kind == "paragraph" else "行"
        return f"第 {span} {unit}"


class TextBlock(BaseModel):
    """Keep extracted text attached to its original position."""

    text: str
    location: SourceLocation


class Chunk(BaseModel):
    """Store an immutable, versioned piece of document evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    document_id: str
    version_id: str
    chunk_id: str
    source_name: str
    snapshot_path: str
    text: str
    location: SourceLocation


class Evidence(Chunk):
    """Attach retrieval relevance to an authoritative local chunk."""

    score: float = 0.0


class EvidenceReference(BaseModel):
    """Bind an exact quotation to a retrieved evidence identifier."""

    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    quote: str = Field(min_length=1)


class Claim(BaseModel):
    """Represent one answer assertion and its supporting references."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    citations: list[EvidenceReference] = Field(min_length=1)


class Draft(BaseModel):
    """Require evidence for every answer assertion."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient", "conflict"]
    claims: list[Claim] = Field(default_factory=list)


class SelectedClaim(BaseModel):
    """Select original source spans for a model-authored assertion."""

    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1)
    citations: list[SpanReference] = Field(min_length=1)


class AnswerSelection(BaseModel):
    """Keep transcription out of the internal answering model contract."""

    model_config = ConfigDict(extra="forbid")
    status: Literal["answered", "insufficient", "conflict"]
    claims: list[SelectedClaim] = Field(default_factory=list)


class Citation(BaseModel):
    """Expose a renderer-owned source reference to clients."""

    number: int
    evidence_id: str
    document_id: str
    version_id: str
    source_name: str
    snapshot_path: str
    location: SourceLocation
    quote: str
