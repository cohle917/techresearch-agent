"""Run explicitly enabled unified research acceptance against real services."""

import asyncio
import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol
from urllib.parse import urlsplit
from uuid import uuid4

import pytest
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from knowledge_agent.catalog import Catalog
from knowledge_agent.config import Settings
from knowledge_agent.storage import KnowledgeBase
from research_assistant.graph import build_default_graph
from research_assistant.models import (
    InternalEvidence,
    ResearchResult,
    SourceMode,
    UnifiedEvidence,
    WebEvidence,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
UNIFIED_FIXTURES = FIXTURES / "unified_research"
KNOWLEDGE_FIXTURES = FIXTURES / "knowledge"


class GoldEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_type: Literal["internal", "web"]
    source: str
    substring: str


class AcceptanceCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    category: str
    language: Literal["zh", "en"]
    source_mode: SourceMode
    question: str
    expected_status: Literal["answered", "partial", "insufficient", "error"]
    required_evidence: list[GoldEvidence]
    expect_conflict: bool = False
    require_analysis: bool = False
    offline_only: bool = False
    faults: dict[str, str] = Field(default_factory=dict)
    manual_review: list[str]


class AcceptanceDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    description: str
    schema_version: int
    knowledge_fixture_dir: str
    cases: list[AcceptanceCase]


class CaseReport(BaseModel):
    case_id: str
    category: str
    question: str
    source_mode: SourceMode
    expected_status: str
    result: ResearchResult | None = None
    retrieved_evidence: list[UnifiedEvidence] = Field(default_factory=list)
    required_evidence: list[GoldEvidence]
    recalled_evidence: int = 0
    cited_evidence: int = 0
    errors: list[str] = Field(default_factory=list)
    manual_review: list[str]
    human_review_status: Literal["pending", "pass", "fail"] = "pending"


class AcceptanceReport(BaseModel):
    collection: str
    local_data_dir: str
    cloud_case_count: int
    offline_case_ids: list[str]
    required_evidence_recall: float
    required_evidence_citation_coverage: float
    human_review_status: str = "pending"
    cases: list[CaseReport]


class CatalogAccess(Protocol):
    catalog: Catalog


class LocalAuditRepository:
    """Open only the existing local catalog, without creating service clients."""

    def __init__(self, settings: Settings) -> None:
        if not (settings.data_dir / "catalog.sqlite3").is_file():
            raise ValueError("The saved acceptance catalog is missing.")
        binding = json.dumps(
            [
                settings.qdrant_url.rstrip("/"),
                settings.qdrant_collection,
                settings.embedding_model,
            ]
        )
        self.catalog = Catalog(settings.data_dir, binding=binding)


def _load_dataset() -> AcceptanceDataset:
    dataset = AcceptanceDataset.model_validate_json(
        (UNIFIED_FIXTURES / "cases.json").read_text(encoding="utf-8")
    )
    assert dataset.schema_version == 1
    assert len({case.id for case in dataset.cases}) == len(dataset.cases)
    cloud = [case for case in dataset.cases if not case.offline_only]
    assert len(cloud) >= 20
    assert {case.language for case in cloud} == {"zh", "en"}
    assert {case.source_mode for case in cloud} == {"internal", "web", "hybrid"}
    for case in dataset.cases:
        assert case.manual_review
        assert not case.faults or case.offline_only
        if case.expected_status in {"answered", "partial"}:
            assert case.required_evidence
        for gold in case.required_evidence:
            if gold.source_type == "internal":
                assert Path(gold.source).name == gold.source
                assert gold.substring in (KNOWLEDGE_FIXTURES / gold.source).read_text(
                    encoding="utf-8"
                )
            else:
                assert urlsplit(gold.source).scheme == "https"
    return dataset


def _canonical_url(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    path = parts.path.rstrip("/")
    # RFC Editor serves the same RFC as .html and .txt; either is authoritative.
    if path.endswith((".html", ".txt")):
        path = path.rsplit(".", 1)[0]
    return (parts.hostname or "").removeprefix("www."), path


def _matches(gold: GoldEvidence, evidence: UnifiedEvidence) -> bool:
    if evidence.source_type != gold.source_type:
        return False
    same_source = (
        evidence.source_name == gold.source
        if isinstance(evidence, InternalEvidence)
        else _canonical_url(evidence.url) == _canonical_url(gold.source)
    )
    if isinstance(evidence, WebEvidence):
        # Gold denotes a passage to retrieve, whose HTML/plain-text wrapping can
        # differ. Citation quotations still require exact original substrings.
        return same_source and " ".join(gold.substring.split()) in " ".join(
            evidence.text.split()
        )
    return same_source and gold.substring in evidence.text


def _evidence_errors(
    evidence: UnifiedEvidence,
    result: ResearchResult,
    settings: Settings,
    repository: CatalogAccess,
) -> list[str]:
    errors: list[str] = []
    if evidence.run_id != result.run_id:
        errors.append("evidence belongs to another run")
    snapshot = Path(evidence.snapshot_path)
    if not snapshot.resolve().is_relative_to(settings.data_dir.resolve()):
        errors.append("snapshot is outside the isolated acceptance data directory")
    try:
        if hashlib.sha256(snapshot.read_bytes()).hexdigest() != evidence.content_hash:
            errors.append("source snapshot hash differs from the evidence manifest")
        if isinstance(evidence, InternalEvidence):
            chunk = repository.catalog.get_chunk(evidence.chunk_id)
            evidence_fields = evidence.model_dump()
            for key, value in chunk.model_dump().items():
                if evidence_fields.get(key) != value:
                    errors.append(
                        f"internal provenance differs from catalog field {key}"
                    )
            if not repository.catalog.is_active(
                evidence.document_id, evidence.version_id
            ):
                errors.append(
                    "internal evidence refers to an inactive document version"
                )
            if (
                repository.catalog.content_hash(evidence.version_id)
                != evidence.content_hash
            ):
                errors.append(
                    "internal evidence hash differs from the authoritative catalog"
                )
            if evidence.text not in snapshot.read_text(encoding="utf-8"):
                errors.append(
                    "internal excerpt is absent from the original Markdown snapshot"
                )
        elif isinstance(evidence, WebEvidence):
            run_dir = settings.data_dir / "research_runs" / result.run_id
            raw = Path(evidence.raw_snapshot_path)
            if not all(
                path.resolve().is_relative_to(run_dir.resolve())
                for path in (snapshot, raw)
            ):
                errors.append("web snapshots are outside the current run directory")
            if (
                hashlib.sha256(raw.read_bytes()).hexdigest()
                != evidence.raw_content_hash
            ):
                errors.append("raw HTTP snapshot hash differs from the manifest")
            if evidence.location.kind != "lines":
                errors.append("web evidence has a non-line source position")
            lines = snapshot.read_text(encoding="utf-8").splitlines(keepends=True)
            start, end = evidence.location.start, evidence.location.end
            if start < 1 or end < start or end > len(lines):
                errors.append("web excerpt has an invalid line range")
            elif evidence.text not in "".join(lines[start - 1 : end]):
                errors.append("web excerpt is absent from its reported snapshot lines")
            fetched = datetime.fromisoformat(evidence.fetched_at.replace("Z", "+00:00"))
            if fetched.tzinfo is None:
                errors.append("web fetch timestamp has no timezone")
            parts = urlsplit(evidence.url)
            if parts.scheme not in {"http", "https"} or not parts.hostname:
                errors.append("web citation has no usable original URL")
    except (OSError, UnicodeError, ValueError, KeyError):
        errors.append(
            "source snapshot, timestamp, or catalog record cannot be verified"
        )
    return errors


def _result_errors(
    case: AcceptanceCase,
    result: ResearchResult,
    evidence: list[UnifiedEvidence],
    settings: Settings,
    repository: CatalogAccess,
) -> list[str]:
    errors: list[str] = []
    if result.status != case.expected_status:
        errors.append(
            f"expected status {case.expected_status}, received {result.status}"
        )
    if not re.fullmatch(r"[0-9a-f]{32}", result.run_id):
        return [*errors, "run_id is not a fresh program-owned UUID"]
    by_id = {item.evidence_id: item for item in evidence}
    if len(by_id) != len(evidence):
        errors.append("evidence manifest contains duplicate IDs")
    for item in evidence:
        errors.extend(_evidence_errors(item, result, settings, repository))
    if [citation.number for citation in result.citations] != list(
        range(1, len(result.citations) + 1)
    ):
        errors.append("citation numbers are not consecutive renderer-owned numbers")
    for citation in result.citations:
        if by_id.get(citation.evidence.evidence_id) != citation.evidence:
            errors.append(
                "citation provenance differs from this run's collector manifest"
            )
        if not citation.quote.strip() or citation.quote not in citation.evidence.text:
            errors.append(
                "citation quote is not a continuous original evidence excerpt"
            )
        try:
            if citation.quote not in Path(citation.evidence.snapshot_path).read_text(
                encoding="utf-8"
            ):
                errors.append(
                    "citation quote is absent from its immutable source snapshot"
                )
        except (OSError, UnicodeError):
            errors.append("citation snapshot cannot be read")
        if f"[{citation.number}]" not in result.answer:
            errors.append(
                "structured citation has no matching marker in the rendered answer"
            )
    for gold in case.required_evidence:
        if not any(_matches(gold, citation.evidence) for citation in result.citations):
            errors.append(f"answer lacks cited required evidence from {gold.source}")
    if case.source_mode != "hybrid" and any(
        item.source_type != case.source_mode for item in evidence
    ):
        errors.append("a restricted source mode collected the other source type")
    if case.expected_status == "insufficient" and result.citations:
        errors.append("an insufficient answer must not manufacture citations")
    if case.expect_conflict and not result.conflicts:
        errors.append("the opposing source claims were not surfaced as a conflict")
    if case.require_analysis and not re.search(
        r"分析|建议|推断|analysis|recommendation", result.answer, re.I
    ):
        errors.append("requested inference or recommendation has no explicit label")
    if result.status in {"answered", "partial"}:
        if not result.coverage or not result.citations:
            errors.append("a published answer lacks coverage or citations")
        if result.status == "answered" and any(
            item.status != "answered" for item in result.coverage
        ):
            errors.append("answered status hides an uncovered task")
    return errors


async def _evaluate(
    settings: Settings,
    tavily_api_key: str,
    dataset: AcceptanceDataset,
    report_dir: Path,
) -> AcceptanceReport:
    graph = build_default_graph(settings, tavily_api_key=tavily_api_key, tracing=False)
    reports: list[CaseReport] = []
    seen_run_ids: set[str] = set()
    # Reopen the ingested catalog to test persistence across repository sessions.
    with KnowledgeBase(settings) as repository:
        for case in dataset.cases:
            if case.offline_only:
                continue
            report = CaseReport(
                case_id=case.id,
                category=case.category,
                question=case.question,
                source_mode=case.source_mode,
                expected_status=case.expected_status,
                required_evidence=case.required_evidence,
                manual_review=case.manual_review,
            )
            try:
                output = await asyncio.wait_for(
                    graph.ainvoke(
                        {
                            "messages": [{"role": "user", "content": case.question}],
                            "source_mode": case.source_mode,
                        }
                    ),
                    timeout=330,
                )
                result = ResearchResult.model_validate(output)
                report.result = result
                manifest = (
                    settings.data_dir
                    / "research_runs"
                    / result.run_id
                    / "evidence.json"
                )
                evidence = (
                    TypeAdapter(list[UnifiedEvidence]).validate_json(
                        manifest.read_text(encoding="utf-8")
                    )
                    if manifest.is_file()
                    else []
                )
                report.retrieved_evidence = evidence
                report.recalled_evidence = sum(
                    any(_matches(gold, item) for item in evidence)
                    for gold in case.required_evidence
                )
                report.cited_evidence = sum(
                    any(
                        _matches(gold, citation.evidence)
                        for citation in result.citations
                    )
                    for gold in case.required_evidence
                )
                report.errors.extend(
                    _result_errors(case, result, evidence, settings, repository)
                )
                if result.run_id in seen_run_ids:
                    report.errors.append(
                        "a previous acceptance question's run_id was reused"
                    )
                seen_run_ids.add(result.run_id)
                result_path = (
                    settings.data_dir / "research_runs" / result.run_id / "result.json"
                )
                saved = ResearchResult.model_validate_json(
                    result_path.read_text(encoding="utf-8")
                )
                if saved != result:
                    report.errors.append(
                        "saved result differs from the public graph output"
                    )
            except Exception as error:
                # Provider exception messages may contain request data or credentials.
                report.errors.append(f"case execution failed: {type(error).__name__}")
            reports.append(report)
            (report_dir / f"{case.id}.json").write_text(
                report.model_dump_json(indent=2), encoding="utf-8"
            )
    return _summarize(settings, dataset, reports)


def _summarize(
    settings: Settings, dataset: AcceptanceDataset, reports: list[CaseReport]
) -> AcceptanceReport:
    required = sum(len(report.required_evidence) for report in reports)
    return AcceptanceReport(
        collection=settings.qdrant_collection,
        local_data_dir=str(settings.data_dir),
        cloud_case_count=len(reports),
        offline_case_ids=[case.id for case in dataset.cases if case.offline_only],
        required_evidence_recall=sum(report.recalled_evidence for report in reports)
        / required
        if required
        else 1.0,
        required_evidence_citation_coverage=sum(
            report.cited_evidence for report in reports
        )
        / required
        if required
        else 1.0,
        cases=reports,
    )


def audit_saved_cases(
    settings: Settings,
    report_dir: Path,
    dataset: AcceptanceDataset | None = None,
) -> AcceptanceReport:
    """Re-audit saved cases locally and rewrite reports without service calls.

    Pass the same collection and data directory used by the original run.
    All expected cloud cases must exist; missing or unreadable cases remain
    failures. Human review is reset to pending, independently of prior reports.
    """
    dataset = dataset if dataset is not None else _load_dataset()
    repository = LocalAuditRepository(settings)
    reports: list[CaseReport] = []
    seen_run_ids: set[str] = set()
    for case in dataset.cases:
        if case.offline_only:
            continue
        path = report_dir / f"{case.id}.json"
        report = CaseReport(
            case_id=case.id,
            category=case.category,
            question=case.question,
            source_mode=case.source_mode,
            expected_status=case.expected_status,
            required_evidence=case.required_evidence,
            manual_review=case.manual_review,
        )
        try:
            saved = CaseReport.model_validate_json(path.read_text(encoding="utf-8"))
            metadata = (
                "case_id",
                "category",
                "question",
                "source_mode",
                "expected_status",
                "required_evidence",
            )
            if any(getattr(saved, key) != getattr(report, key) for key in metadata):
                report.errors.append(
                    "saved case metadata differs from the current annotated case"
                )
            report.result = saved.result
            report.retrieved_evidence = saved.retrieved_evidence
            result, evidence = report.result, report.retrieved_evidence
            if result is None:
                report.errors.append("saved case has no graph result")
            else:
                report.recalled_evidence = sum(
                    any(_matches(gold, item) for item in evidence)
                    for gold in case.required_evidence
                )
                report.cited_evidence = sum(
                    any(
                        _matches(gold, citation.evidence)
                        for citation in result.citations
                    )
                    for gold in case.required_evidence
                )
                report.errors.extend(
                    _result_errors(case, result, evidence, settings, repository)
                )
                if result.run_id in seen_run_ids:
                    report.errors.append(
                        "a previous acceptance question's run_id was reused"
                    )
                seen_run_ids.add(result.run_id)
                if re.fullmatch(r"[0-9a-f]{32}", result.run_id):
                    directory = settings.data_dir / "research_runs" / result.run_id
                    manifest = TypeAdapter(list[UnifiedEvidence]).validate_json(
                        (directory / "evidence.json").read_text(encoding="utf-8")
                    )
                    if manifest != evidence:
                        report.errors.append(
                            "saved retrieved evidence differs from the collector manifest"
                        )
                    saved_result = ResearchResult.model_validate_json(
                        (directory / "result.json").read_text(encoding="utf-8")
                    )
                    if saved_result != result:
                        report.errors.append(
                            "saved result differs from the public graph output"
                        )
        except Exception as error:
            report.errors.append(f"saved case audit failed: {type(error).__name__}")
        reports.append(report)
        path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    summary = _summarize(settings, dataset, reports)
    (report_dir.parent / "research_acceptance_report.json").write_text(
        summary.model_dump_json(indent=2), encoding="utf-8"
    )
    return summary


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_RESEARCH_ASSISTANT_CLOUD_TESTS") != "1",
    reason="Set RUN_RESEARCH_ASSISTANT_CLOUD_TESTS=1 to allow isolated cloud writes and paid research calls.",
)
def test_research_assistant_cloud_acceptance(
    tmp_path: Path, record_property: Callable[[str, object], None]
) -> None:
    """Verify real internal, web and hybrid research with auditable provenance."""
    base = Settings.from_env()
    tavily_api_key = os.getenv("TAVILY_API_KEY", "")
    missing = [
        name
        for name, value in (
            ("QDRANT_URL", base.qdrant_url),
            ("QDRANT_API_KEY", base.qdrant_api_key),
            ("DEEPSEEK_API_KEY", base.deepseek_api_key),
            ("TAVILY_API_KEY", tavily_api_key),
        )
        if not value
    ]
    if missing:
        pytest.fail("Explicit unified cloud acceptance requires: " + ", ".join(missing))
    dataset = _load_dataset()
    settings = base.model_copy(
        update={
            "qdrant_collection": f"research_acceptance_{uuid4().hex}",
            "data_dir": tmp_path / "research_data",
            "knowledge_tracing": False,
        }
    )
    report_dir = tmp_path / "research_acceptance_cases"
    report_dir.mkdir()
    record_property("research_acceptance_collection", settings.qdrant_collection)
    record_property("research_acceptance_data_dir", str(settings.data_dir))
    record_property("research_acceptance_case_reports", str(report_dir))
    with KnowledgeBase(settings) as repository:
        for source in sorted(KNOWLEDGE_FIXTURES.glob("*.md")):
            repository.ingest(source)
    report = asyncio.run(_evaluate(settings, tavily_api_key, dataset, report_dir))
    report_path = tmp_path / "research_acceptance_report.json"
    report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    review_path = tmp_path / "research_acceptance_manual_review.md"
    lines = [
        "# Unified research manual review",
        "",
        "Automated provenance checks do not establish semantic support or sound inference.",
        "Review every case below before recording human_review_status=pass.",
        "",
    ]
    for case in report.cases:
        lines.extend([f"## {case.case_id}", "", case.question, ""])
        lines.extend(f"- [ ] {item}" for item in case.manual_review)
        lines.extend(
            [
                "- [ ] Open the cited original snapshots and verify that each quotation supports the associated assertion.",
                "- [ ] Check missing evidence, collection errors, conflicts, and the distinction between facts and inference.",
                f"- Case report: `{report_dir / (case.case_id + '.json')}`",
                "",
            ]
        )
    review_path.write_text("\n".join(lines), encoding="utf-8")
    record_property("research_acceptance_report", str(report_path))
    record_property("research_acceptance_manual_review", str(review_path))
    failures = [
        f"{case.case_id}: {', '.join(case.errors)}"
        for case in report.cases
        if case.errors
    ]
    assert report.required_evidence_recall >= 0.90, (
        f"Required evidence recall was {report.required_evidence_recall:.1%}; see {report_path}"
    )
    assert not failures, f"Acceptance failures (report: {report_path}):\n" + "\n".join(
        failures
    )
