"""Check saved acceptance provenance locally without calling providers."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from knowledge_agent.catalog import Catalog
from knowledge_agent.config import Settings
from knowledge_agent.models import Chunk, SourceLocation
from research_assistant.models import (
    Coverage,
    InternalEvidence,
    ResearchResult,
    UnifiedCitation,
    WebEvidence,
)

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "integration_tests"
    / "test_research_assistant_cloud.py"
)
SPEC = importlib.util.spec_from_file_location("unified_acceptance_script", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
acceptance = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(acceptance)


@pytest.fixture
def saved_case(tmp_path: Path) -> SimpleNamespace:
    settings = Settings(
        data_dir=tmp_path / "data",
        qdrant_url="https://offline.example.qdrant.io",
        qdrant_collection="offline_acceptance",
    )
    settings.data_dir.mkdir()
    snapshot = settings.data_dir / "policy.md"
    snapshot.write_text("RTO 为 4 小时。", encoding="utf-8")
    digest = hashlib.sha256(snapshot.read_bytes()).hexdigest()
    chunk = Chunk(
        document_id="document-one",
        version_id="version-one",
        chunk_id="chunk-one",
        source_name="policy.md",
        snapshot_path=str(snapshot),
        text=snapshot.read_text(encoding="utf-8"),
        location=SourceLocation(kind="lines", start=1, end=1),
    )
    catalog = Catalog(
        settings.data_dir,
        binding=json.dumps(
            [
                settings.qdrant_url,
                settings.qdrant_collection,
                settings.embedding_model,
            ]
        ),
    )
    catalog.stage(
        document_id=chunk.document_id,
        version_id=chunk.version_id,
        source_path=str(snapshot),
        content_hash=digest,
        chunks=[chunk],
    )
    catalog.activate(chunk.document_id, chunk.version_id)
    evidence = InternalEvidence(
        **chunk.model_dump(),
        evidence_id="internal:chunk-one",
        run_id="a" * 32,
        content_hash=digest,
    )
    result = ResearchResult(
        run_id=evidence.run_id,
        answer="RTO 为 4 小时。[1]",
        status="answered",
        citations=[UnifiedCitation(number=1, evidence=evidence, quote=evidence.text)],
        coverage=[
            Coverage(task_id="task-one", question="RTO 是多少？", status="answered")
        ],
    )
    case = acceptance.AcceptanceCase(
        id="saved-one",
        category="internal_lookup",
        language="zh",
        source_mode="internal",
        question="RTO 是多少？",
        expected_status="answered",
        required_evidence=[
            acceptance.GoldEvidence(
                source_type="internal",
                source="policy.md",
                substring="4 小时",
            )
        ],
        manual_review=["核对 RTO。"],
    )
    report = acceptance.CaseReport(
        case_id=case.id,
        category=case.category,
        question=case.question,
        source_mode=case.source_mode,
        expected_status=case.expected_status,
        result=result,
        retrieved_evidence=[evidence],
        required_evidence=case.required_evidence,
        errors=["internal provenance differs from catalog field location"],
        manual_review=case.manual_review,
        human_review_status="fail",
    )
    report_dir = tmp_path / "case_reports"
    report_dir.mkdir()
    (report_dir / f"{case.id}.json").write_text(
        report.model_dump_json(), encoding="utf-8"
    )
    run_dir = settings.data_dir / "research_runs" / result.run_id
    run_dir.mkdir(parents=True)
    (run_dir / "result.json").write_text(result.model_dump_json(), encoding="utf-8")
    (run_dir / "evidence.json").write_text(
        json.dumps([evidence.model_dump(mode="json")], ensure_ascii=False),
        encoding="utf-8",
    )
    dataset = acceptance.AcceptanceDataset(
        description="One local provenance regression.",
        schema_version=1,
        knowledge_fixture_dir="unused",
        cases=[case],
    )
    return SimpleNamespace(
        settings=settings,
        repository=SimpleNamespace(catalog=catalog),
        evidence=evidence,
        result=result,
        dataset=dataset,
        report_dir=report_dir,
        case=case,
        report=report,
    )


def test_internal_provenance_accepts_identical_nested_location(
    saved_case: SimpleNamespace,
) -> None:
    errors = acceptance._evidence_errors(
        saved_case.evidence,
        saved_case.result,
        saved_case.settings,
        saved_case.repository,
    )
    assert errors == []


@pytest.mark.parametrize(
    "field,value",
    [
        ("location", SourceLocation(kind="lines", start=2, end=2)),
        ("source_name", "forged-policy.md"),
        ("document_id", "forged-document"),
    ],
)
def test_internal_provenance_rejects_tampering(
    saved_case: SimpleNamespace, field: str, value: object
) -> None:
    changed = saved_case.evidence.model_copy(update={field: value})
    errors = acceptance._evidence_errors(
        changed, saved_case.result, saved_case.settings, saved_case.repository
    )
    assert f"internal provenance differs from catalog field {field}" in errors


def test_saved_case_reaudit_recomputes_errors_and_resets_human_review(
    saved_case: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_cloud(*args: object, **kwargs: object) -> None:
        pytest.fail("Re-audit must not construct a graph or cloud repository.")

    monkeypatch.setattr(acceptance, "build_default_graph", no_cloud)
    monkeypatch.setattr(acceptance, "KnowledgeBase", no_cloud)
    report = acceptance.audit_saved_cases(
        saved_case.settings, saved_case.report_dir, saved_case.dataset
    )
    assert report.required_evidence_recall == 1.0
    assert report.required_evidence_citation_coverage == 1.0
    assert report.human_review_status == "pending"
    assert report.cases[0].errors == []
    assert report.cases[0].human_review_status == "pending"
    updated = acceptance.CaseReport.model_validate_json(
        (saved_case.report_dir / "saved-one.json").read_text(encoding="utf-8")
    )
    assert updated.errors == []
    assert updated.recalled_evidence == updated.cited_evidence == 1
    assert (saved_case.report_dir.parent / "research_acceptance_report.json").is_file()


def test_saved_case_reaudit_retains_real_provenance_failures(
    saved_case: SimpleNamespace,
) -> None:
    changed = saved_case.evidence.model_copy(
        update={
            "location": SourceLocation(kind="lines", start=2, end=2),
        }
    )
    saved_case.report.retrieved_evidence = [changed]
    (saved_case.report_dir / "saved-one.json").write_text(
        saved_case.report.model_dump_json(), encoding="utf-8"
    )
    report = acceptance.audit_saved_cases(
        saved_case.settings, saved_case.report_dir, saved_case.dataset
    )
    assert (
        "internal provenance differs from catalog field location"
        in report.cases[0].errors
    )
    assert (
        "saved retrieved evidence differs from the collector manifest"
        in report.cases[0].errors
    )


@pytest.fixture
def web_case(saved_case: SimpleNamespace) -> SimpleNamespace:
    run_id = "b" * 32
    directory = saved_case.settings.data_dir / "research_runs" / run_id
    directory.mkdir(parents=True)
    snapshot = directory / "rfc9110.md"
    text = "HTTP 503 may reflect temporary overload\nor scheduled maintenance."
    snapshot.write_text(text, encoding="utf-8")
    raw = directory / "rfc9110.raw"
    raw.write_bytes(b"controlled offline HTTP response")
    evidence = WebEvidence(
        evidence_id="web:rfc9110",
        run_id=run_id,
        text=text,
        source_name="RFC 9110",
        snapshot_path=str(snapshot),
        content_hash=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
        location=SourceLocation(kind="lines", start=1, end=2),
        url="https://www.rfc-editor.org/rfc/rfc9110.html",
        fetched_at="2026-10-26T00:00:00Z",
        raw_snapshot_path=str(raw),
        raw_content_hash=hashlib.sha256(raw.read_bytes()).hexdigest(),
    )
    gold = acceptance.GoldEvidence(
        source_type="web",
        source=evidence.url,
        substring="temporary overload or scheduled maintenance",
    )
    case = acceptance.AcceptanceCase(
        id="wrapped-web",
        category="web_lookup",
        language="en",
        source_mode="web",
        question="Which conditions can cause HTTP 503?",
        expected_status="answered",
        required_evidence=[gold],
        manual_review=["Check the original conditions."],
    )
    result = ResearchResult(
        run_id=run_id,
        answer="Temporary overload or scheduled maintenance.[1]",
        status="answered",
        citations=[
            UnifiedCitation(
                number=1,
                evidence=evidence,
                quote="temporary overload\nor scheduled maintenance",
            )
        ],
        coverage=[
            Coverage(task_id="task-one", question=case.question, status="answered")
        ],
    )
    return SimpleNamespace(
        settings=saved_case.settings,
        repository=saved_case.repository,
        evidence=evidence,
        gold=gold,
        case=case,
        result=result,
    )


def test_web_gold_accepts_wrapped_text_without_changing_original_quote(
    web_case: SimpleNamespace,
) -> None:
    assert acceptance._matches(web_case.gold, web_case.evidence)
    assert (
        acceptance._result_errors(
            web_case.case,
            web_case.result,
            [web_case.evidence],
            web_case.settings,
            web_case.repository,
        )
        == []
    )
    assert "\n" in web_case.result.citations[0].quote


@pytest.mark.parametrize(
    "change",
    [
        {"text": "permanent overload\nor scheduled maintenance"},
        {"url": "https://unrelated.example/rfc/rfc9110.html"},
    ],
)
def test_web_gold_rejects_changed_words_or_source(
    web_case: SimpleNamespace, change: dict
) -> None:
    assert not acceptance._matches(
        web_case.gold, web_case.evidence.model_copy(update=change)
    )


def test_internal_gold_still_requires_exact_whitespace(
    saved_case: SimpleNamespace,
) -> None:
    gold = acceptance.GoldEvidence(
        source_type="internal",
        source="policy.md",
        substring="RTO 为\n4 小时。",
    )
    assert not acceptance._matches(gold, saved_case.evidence)


@pytest.mark.parametrize(
    "quote",
    [
        "temporary overload or scheduled maintenance",
        "temporary overload scheduled maintenance",
    ],
)
def test_web_quote_cannot_join_lines_or_separate_passages(
    web_case: SimpleNamespace, quote: str
) -> None:
    result = web_case.result.model_copy(
        update={
            "citations": [
                UnifiedCitation(number=1, evidence=web_case.evidence, quote=quote)
            ],
        }
    )
    errors = acceptance._result_errors(
        web_case.case,
        result,
        [web_case.evidence],
        web_case.settings,
        web_case.repository,
    )
    assert "citation quote is not a continuous original evidence excerpt" in errors
    assert "citation quote is absent from its immutable source snapshot" in errors
