"""Define the unified research and evidence contracts."""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from knowledge_agent.models import SourceLocation
from knowledge_agent.quotations import SpanReference

SourceMode = Literal["internal", "web", "hybrid"]


class ResearchTask(BaseModel):
    """Describe one independently answerable part of the question."""

    model_config = ConfigDict(extra="forbid")
    task_id: str
    question: str = Field(min_length=1)
    internal_query: str = ""
    web_query: str = ""
    web_urls: list[str] = Field(default_factory=list)
    require_internal: bool = False


class ResearchPlan(BaseModel):
    """Limit research to three scoped tasks and select an output length."""

    model_config = ConfigDict(extra="forbid")
    layout: Literal["short", "report"] = "short"
    strategy: Literal["auto", "direct", "research"] = "auto"
    tasks: list[ResearchTask] = Field(min_length=1, max_length=3)


class EvidenceBase(BaseModel):
    """Keep trusted source metadata separate from model-authored claims."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    evidence_id: str
    run_id: str
    text: str = Field(min_length=1)
    source_name: str
    snapshot_path: str
    content_hash: str
    location: SourceLocation


class InternalEvidence(EvidenceBase):
    """Preserve the original internal document identity and position."""

    source_type: Literal["internal"] = "internal"
    document_id: str
    version_id: str
    chunk_id: str


class WebEvidence(EvidenceBase):
    """Bind a webpage passage to its response and extracted-text snapshots."""

    source_type: Literal["web"] = "web"
    url: str
    fetched_at: str
    raw_snapshot_path: str
    raw_content_hash: str


UnifiedEvidence = Annotated[
    InternalEvidence | WebEvidence, Field(discriminator="source_type")
]


class CollectionResult(BaseModel):
    """Return authoritative passages and controlled collection failures."""

    task_id: str
    source: Literal["internal", "web"]
    evidence: list[UnifiedEvidence] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


class Reference(BaseModel):
    """Require a continuous original quotation from this run's evidence."""

    model_config = ConfigDict(extra="forbid")
    evidence_id: str
    quote: str = Field(min_length=1, max_length=600)


class ReportClaim(BaseModel):
    """Label facts and inferences and attach their supporting sources."""

    model_config = ConfigDict(extra="forbid")
    claim_id: str
    task_id: str
    kind: Literal["fact", "analysis", "recommendation"]
    text: str = Field(min_length=1)
    references: list[Reference] = Field(min_length=1)


class ReportConflict(BaseModel):
    """Identify opposing cited claims without silently choosing a winner."""

    model_config = ConfigDict(extra="forbid")
    claim_ids: list[str] = Field(min_length=2)
    explanation: str = Field(min_length=1)


class ReportDraft(BaseModel):
    """Keep every substantive report sentence inside a verifiable claim."""

    model_config = ConfigDict(extra="forbid")
    claims: list[ReportClaim] = Field(default_factory=list)
    conflicts: list[ReportConflict] = Field(default_factory=list)


class SelectedReportClaim(BaseModel):
    """Let the drafting model select sources without writing quotations."""

    model_config = ConfigDict(extra="forbid")
    claim_id: str
    task_id: str
    kind: Literal["fact", "analysis", "recommendation"]
    text: str = Field(min_length=1)
    references: list[SpanReference] = Field(min_length=1)


class ReportSelection(BaseModel):
    """Accept model-authored claims with program-issued source span IDs."""

    model_config = ConfigDict(extra="forbid")
    claims: list[SelectedReportClaim] = Field(default_factory=list)
    conflicts: list[ReportConflict] = Field(default_factory=list)


class ClaimVerdict(BaseModel):
    """Record the independent audit of a claim and its cited inference."""

    model_config = ConfigDict(extra="forbid")
    claim_id: str
    supported: bool
    reason: str = Field(default="", max_length=500)


class TaskVerdict(BaseModel):
    """Record whether the verified report answers one planned subquestion."""

    model_config = ConfigDict(extra="forbid")
    task_id: str
    covered: bool


class ReportVerification(BaseModel):
    """Require complete audits of assertions, coverage and source conflicts."""

    model_config = ConfigDict(extra="forbid")
    claims: list[ClaimVerdict]
    tasks: list[TaskVerdict]
    conflicts_complete: bool
    conflicts_supported: bool
    has_relevant_answer: bool = False


class Coverage(BaseModel):
    """Expose missing answers without inventing a reason for absent evidence."""

    task_id: str
    question: str
    status: Literal["answered", "insufficient", "error"]
    errors: list[str] = Field(default_factory=list)
    note: str = ""


class UnifiedCitation(BaseModel):
    """Expose renderer-owned provenance for both document and web sources."""

    number: int
    evidence: UnifiedEvidence
    quote: str


class ResearchResult(BaseModel):
    """Return only the final verified report and its audit metadata."""

    run_id: str
    answer: str
    status: Literal["answered", "partial", "insufficient", "error"]
    citations: list[UnifiedCitation] = Field(default_factory=list)
    coverage: list[Coverage] = Field(default_factory=list)
    conflicts: list[ReportConflict] = Field(default_factory=list)
