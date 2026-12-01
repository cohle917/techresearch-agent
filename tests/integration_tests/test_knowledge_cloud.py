"""Run explicitly enabled Qdrant Cloud and DeepSeek acceptance checks."""

import asyncio
import os
from collections.abc import Callable
from pathlib import Path
from typing import Literal
from uuid import uuid4

import pytest
from pydantic import BaseModel, ConfigDict, Field

from knowledge_agent.answering import (
    StructuredInvoker,
    answer_question,
    create_models,
)
from knowledge_agent.config import Settings
from knowledge_agent.models import Citation, Evidence
from knowledge_agent.storage import KnowledgeBase

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "knowledge"


class GoldEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    substring: str


class AcceptanceCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    category: str
    question: str
    expected_status: Literal["answered", "insufficient", "conflict"]
    required_evidence: list[GoldEvidence]


class AcceptanceDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str
    cases: list[AcceptanceCase]


class CaseReport(BaseModel):
    case_id: str
    question: str
    expected_status: str
    actual_status: str
    answer: str
    citations: list[Citation]
    recalled_evidence: int
    required_evidence: int
    errors: list[str] = Field(default_factory=list)


class AcceptanceReport(BaseModel):
    collection: str
    local_data_dir: str
    recall_at_8: float
    cases: list[CaseReport]


def _load_dataset() -> AcceptanceDataset:
    dataset = AcceptanceDataset.model_validate_json(
        (FIXTURES / "cases.json").read_text(encoding="utf-8")
    )
    assert len(dataset.cases) >= 20
    assert len({case.id for case in dataset.cases}) == len(dataset.cases)
    for case in dataset.cases:
        assert bool(case.required_evidence) == (case.expected_status != "insufficient")
        for gold in case.required_evidence:
            assert gold.substring in (FIXTURES / gold.source).read_text(
                encoding="utf-8"
            )
    return dataset


def _matches(gold: GoldEvidence, evidence: Evidence) -> bool:
    return evidence.source_name == gold.source and gold.substring in evidence.text


def _citation_errors(citations: list[Citation], evidence: list[Evidence]) -> list[str]:
    errors: list[str] = []
    retrieved = {item.chunk_id: item for item in evidence}
    for citation in citations:
        item = retrieved.get(citation.evidence_id)
        if item is None:
            errors.append("citation refers to an evidence ID outside this retrieval")
        elif (
            citation.document_id != item.document_id
            or citation.version_id != item.version_id
            or citation.source_name != item.source_name
            or citation.location != item.location
            or citation.snapshot_path != item.snapshot_path
        ):
            errors.append("citation provenance differs from the retrieved evidence")
        elif not citation.quote.strip() or citation.quote not in item.text:
            errors.append("citation quote is not an exact retrieved excerpt")
        elif citation.quote not in Path(citation.snapshot_path).read_text(
            encoding="utf-8"
        ):
            errors.append(
                "citation quote is absent from the original Markdown snapshot"
            )
    return errors


async def _evaluate_case(
    case: AcceptanceCase,
    repository: KnowledgeBase,
    draft_model: StructuredInvoker,
    verifier_model: StructuredInvoker,
) -> CaseReport:
    evidence = repository.search(case.question, limit=8)
    assert len(evidence) <= 8
    recalled = sum(
        any(_matches(gold, item) for item in evidence)
        for gold in case.required_evidence
    )
    result = await answer_question(case.question, evidence, draft_model, verifier_model)
    errors = _citation_errors(result.citations, evidence)
    if result.status != case.expected_status:
        errors.append(
            f"expected status {case.expected_status}, received {result.status}"
        )
    cited_ids = {citation.evidence_id for citation in result.citations}
    if case.expected_status == "insufficient":
        if result.citations:
            errors.append("an insufficient answer must not manufacture citations")
    else:
        for gold in case.required_evidence:
            if not any(
                item.chunk_id in cited_ids and _matches(gold, item) for item in evidence
            ):
                errors.append(
                    f"answer lacks citation to required evidence in {gold.source}"
                )
    return CaseReport(
        case_id=case.id,
        question=case.question,
        expected_status=case.expected_status,
        actual_status=result.status,
        answer=result.answer,
        citations=result.citations,
        recalled_evidence=recalled,
        required_evidence=len(case.required_evidence),
        errors=errors,
    )


async def _evaluate(settings: Settings, dataset: AcceptanceDataset) -> AcceptanceReport:
    draft_model, verifier_model = create_models(settings)
    reports: list[CaseReport] = []
    # Reopen the repository to prove that ingestion survives a separate session.
    with KnowledgeBase(settings) as repository:
        for case in dataset.cases:
            reports.append(
                await _evaluate_case(case, repository, draft_model, verifier_model)
            )
    recalled = sum(report.recalled_evidence for report in reports)
    required = sum(report.required_evidence for report in reports)
    return AcceptanceReport(
        collection=settings.qdrant_collection,
        local_data_dir=str(settings.data_dir),
        recall_at_8=recalled / required,
        cases=reports,
    )


@pytest.mark.skipif(
    os.getenv("RUN_KNOWLEDGE_CLOUD_TESTS") != "1",
    reason="Set RUN_KNOWLEDGE_CLOUD_TESTS=1 to allow cloud writes and paid model calls.",
)
def test_knowledge_cloud_acceptance(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Check gold recall, answer status, and exact provenance against real services."""
    base = Settings.from_env()
    missing = [
        name
        for name, value in (
            ("QDRANT_URL", base.qdrant_url),
            ("QDRANT_API_KEY", base.qdrant_api_key),
            ("DEEPSEEK_API_KEY", base.deepseek_api_key),
        )
        if not value
    ]
    if missing:
        pytest.fail("Explicit cloud acceptance requires: " + ", ".join(missing))
    dataset = _load_dataset()
    settings = base.model_copy(
        update={
            "qdrant_collection": f"knowledge_acceptance_{uuid4().hex}",
            "data_dir": tmp_path / "knowledge",
        }
    )
    record_property("knowledge_acceptance_collection", settings.qdrant_collection)
    record_property("knowledge_acceptance_data_dir", str(settings.data_dir))
    with KnowledgeBase(settings) as repository:
        for source in sorted(FIXTURES.glob("*.md")):
            first = repository.ingest(source)
            duplicate = repository.ingest(source)
            assert (first.document_id, first.version_id) == (
                duplicate.document_id,
                duplicate.version_id,
            )
    report = asyncio.run(_evaluate(settings, dataset))
    report_path = tmp_path / "knowledge_acceptance_report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    record_property("knowledge_acceptance_report", str(report_path))
    failures = [
        f"{case.case_id}: {', '.join(case.errors)}"
        for case in report.cases
        if case.errors
    ]
    assert report.recall_at_8 >= 0.90, (
        f"Gold evidence recall@8 was {report.recall_at_8:.1%}; see {report_path}"
    )
    assert not failures, f"Acceptance failures (report: {report_path}):\n" + "\n".join(
        failures
    )
