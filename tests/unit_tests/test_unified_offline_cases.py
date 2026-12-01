"""Exercise six annotated orchestration cases with entirely controlled adapters.

The fixed planner, writer, and verifier establish expected orchestration inputs;
their success does not measure a real model's semantic support or answer quality.
No service clients are constructed and no webpages are fetched.
"""

import hashlib
import json
from pathlib import Path
from typing import Literal

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda

from knowledge_agent.models import SourceLocation
from knowledge_agent.quotations import SpanReference
from research_assistant.graph import build_graph
from research_assistant.models import (
    ClaimVerdict,
    CollectionResult,
    InternalEvidence,
    ReportDraft,
    ReportSelection,
    ReportVerification,
    ResearchPlan,
    ResearchResult,
    ResearchTask,
    SelectedReportClaim,
    TaskVerdict,
    UnifiedEvidence,
    WebEvidence,
)
from research_assistant.registry import EvidenceRegistry

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
DATASET = json.loads(
    (FIXTURES / "unified_research" / "cases.json").read_text(encoding="utf-8")
)
OFFLINE_CASES = [case for case in DATASET["cases"] if case["offline_only"]]
WEB_FIXTURES = {
    item["id"]: item
    for item in json.loads(
        (FIXTURES / "unified_research" / "offline_web.json").read_text(encoding="utf-8")
    )["sources"]
}
Source = Literal["internal", "web"]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ControlledCollector:
    """Register fixture evidence, return nothing, or raise the annotated failure."""

    def __init__(self, case: dict, source: Source, directory: Path) -> None:
        self.case = case
        self.source = source
        self.directory = directory
        self.closed = False
        self.calls = 0

    async def collect(
        self, task: ResearchTask, registry: EvidenceRegistry
    ) -> CollectionResult:
        self.calls += 1
        fault = self.case["faults"].get(self.source)
        if fault == "error":
            raise RuntimeError("controlled offline collection failure")
        if fault == "empty":
            return CollectionResult(task_id=task.task_id, source=self.source)
        if self.source == "internal":
            filename = (
                "travel_policy.md" if fault == "irrelevant" else "platform_overview.md"
            )
            source = FIXTURES / "knowledge" / filename
            self.directory.mkdir(parents=True, exist_ok=True)
            snapshot = self.directory / filename
            snapshot.write_bytes(source.read_bytes())
            text = snapshot.read_text(encoding="utf-8")
            evidence: UnifiedEvidence = InternalEvidence(
                evidence_id=f"internal:{filename}",
                run_id=registry.run_id,
                text=text,
                source_name=filename,
                snapshot_path=str(snapshot),
                content_hash=digest(snapshot),
                location=SourceLocation(
                    kind="lines", start=1, end=len(text.splitlines())
                ),
                document_id=f"fixture:{filename}",
                version_id=digest(snapshot),
                chunk_id=f"fixture-chunk:{filename}",
            )
        else:
            fixture_id = (
                "rfc9110_503" if self.case["id"] == "u24" else "rfc8259_encoding"
            )
            record = WEB_FIXTURES[fixture_id]
            directory = registry.run_dir / "offline_web"
            directory.mkdir(parents=True, exist_ok=True)
            snapshot = directory / f"{fixture_id}.md"
            raw = directory / f"{fixture_id}.raw"
            snapshot.write_text(record["text"], encoding="utf-8")
            # This is a simulated collector response, explicitly identified by
            # the fixture as synthetic; it is never presented as a live fetch.
            raw.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            evidence = WebEvidence(
                evidence_id=f"web:{fixture_id}",
                run_id=registry.run_id,
                text=record["text"],
                source_name=record["source_name"],
                snapshot_path=str(snapshot),
                content_hash=digest(snapshot),
                location=SourceLocation(
                    kind="lines", start=1, end=len(record["text"].splitlines())
                ),
                url=record["url"],
                fetched_at="2026-10-26T00:00:00Z",
                raw_snapshot_path=str(raw),
                raw_content_hash=digest(raw),
            )
        registry.register(evidence)
        return CollectionResult(
            task_id=task.task_id, source=self.source, evidence=[evidence]
        )

    def close(self) -> None:
        self.closed = True


def controlled_plan(case: dict) -> ResearchPlan:
    sources: list[Source] = (
        ["internal", "web"]
        if case["source_mode"] == "hybrid"
        else [case["source_mode"]]
    )
    return ResearchPlan(
        tasks=[
            ResearchTask(
                task_id=f"planner-{index}",
                question=f"{source} subquestion: {case['question']}",
                internal_query=case["question"] if source == "internal" else "",
                web_query="RFC 9110 503 conditions"
                if source == "web" and case["id"] == "u24"
                else "RFC 8259 JSON encoding"
                if source == "web"
                else "",
                require_internal=source == "internal",
            )
            for index, source in enumerate(sources, 1)
        ]
    )


class ControlledModels:
    """Supply fixed supported gold claims and fixed task coverage expectations."""

    def __init__(self, case: dict) -> None:
        self.case = case
        self.writer_calls = 0
        self.verifier_calls = 0

    def write(self, messages: list[BaseMessage]) -> ReportSelection:
        self.writer_calls += 1
        payload = json.loads(str(messages[-1].content))
        assert payload["question"] == self.case["question"]
        tasks = ResearchPlan.model_validate(payload["plan"]).tasks
        claims: list[SelectedReportClaim] = []
        for gold in self.case["required_evidence"]:
            item = next(
                item
                for item in payload["evidence"]
                if (
                    item["source_type"] == gold["source_type"]
                    and (item.get("url") or item["source_name"]) == gold["source"]
                    and gold["substring"] in item["text"]
                )
            )
            task = next(
                task
                for task in tasks
                if bool(task.internal_query) == (gold["source_type"] == "internal")
            )
            claims.append(
                SelectedReportClaim(
                    claim_id=f"claim-{len(claims) + 1}",
                    task_id=task.task_id,
                    kind="fact",
                    text=gold["substring"],
                    references=[
                        SpanReference(
                            evidence_id=item["evidence_id"], span_id=span["span_id"]
                        )
                        for span in item["quote_spans"]
                        if gold["substring"] in span["text"]
                    ],
                )
            )
        return ReportSelection(claims=claims)

    def verify(self, messages: list[BaseMessage]) -> ReportVerification:
        self.verifier_calls += 1
        payload = json.loads(str(messages[-1].content))
        plan = ResearchPlan.model_validate(payload["plan"])
        draft = ReportDraft.model_validate(payload["proposed_answer"])
        answered = {claim.task_id for claim in draft.claims}
        return ReportVerification(
            claims=[
                ClaimVerdict(claim_id=claim.claim_id, supported=True)
                for claim in draft.claims
            ],
            tasks=[
                TaskVerdict(task_id=task.task_id, covered=task.task_id in answered)
                for task in plan.tasks
            ],
            conflicts_complete=True,
            conflicts_supported=True,
            has_relevant_answer=bool(draft.claims),
        )


@pytest.mark.parametrize("case", OFFLINE_CASES, ids=lambda case: case["id"])
async def test_annotated_offline_orchestration(case: dict, tmp_path: Path) -> None:
    assert len(OFFLINE_CASES) == 6
    created: dict[Source, ControlledCollector] = {}
    planner_calls = []
    models = ControlledModels(case)

    def factory(source: Source):
        def create() -> ControlledCollector:
            assert case["source_mode"] in {source, "hybrid"}, (
                "restricted source factory was initialized"
            )
            assert source not in created, "collector factory was reused within this run"
            collector = ControlledCollector(case, source, tmp_path / "internal_sources")
            created[source] = collector
            return collector

        return create

    def plan(messages: list[BaseMessage]) -> ResearchPlan:
        planner_calls.append(messages)
        assert json.loads(str(messages[-1].content))["question"] == case["question"]
        return controlled_plan(case)

    graph = build_graph(
        factory("internal"),
        factory("web"),
        RunnableLambda(plan),
        RunnableLambda(models.write),
        RunnableLambda(models.verify),
        data_dir=tmp_path,
    )
    result = ResearchResult.model_validate(
        await graph.ainvoke(
            {
                "messages": [{"role": "user", "content": case["question"]}],
                "source_mode": case["source_mode"],
            }
        )
    )
    assert result.status == case["expected_status"]
    expected_sources = (
        {"internal", "web"}
        if case["source_mode"] == "hybrid"
        else {case["source_mode"]}
    )
    assert set(created) == expected_sources
    assert all(item.closed and item.calls == 1 for item in created.values())
    assert len(planner_calls) == 1
    run_dir = tmp_path / "research_runs" / result.run_id
    evidence = EvidenceRegistry.load(result.run_id, run_dir).values()
    assert {item.source_type for item in evidence} <= expected_sources
    assert all(item.run_id == result.run_id for item in evidence)
    assert models.writer_calls == models.verifier_calls == (1 if evidence else 0)
    assert result.coverage

    for citation in result.citations:
        assert citation.evidence in evidence
        assert citation.quote and citation.quote in citation.evidence.text
        assert citation.quote in Path(citation.evidence.snapshot_path).read_text(
            encoding="utf-8"
        )
        assert citation.evidence.source_type in expected_sources
    for gold in case["required_evidence"]:
        assert any(
            citation.evidence.source_type == gold["source_type"]
            and (
                getattr(citation.evidence, "url", None) or citation.evidence.source_name
            )
            == gold["source"]
            and gold["substring"] in citation.quote
            for citation in result.citations
        )
    if result.status == "partial":
        assert result.citations
        assert sum(item.status == "answered" for item in result.coverage) == 1
        missing = [item for item in result.coverage if item.status != "answered"]
        assert len(missing) == 1
        has_collection_error = "error" in case["faults"].values()
        assert missing[0].status == (
            "error" if has_collection_error else "insufficient"
        )
        assert bool(missing[0].errors) == has_collection_error
        assert "覆盖情况" in result.answer
        assert (run_dir / "report.md").read_text(encoding="utf-8") == result.answer
    else:
        assert not result.citations and not result.conflicts
        assert not (run_dir / "report.md").exists()
        assert all(item.status != "answered" for item in result.coverage)
        assert "[1]" not in result.answer
    if case["id"] == "u28":
        assert len(evidence) == 1 and evidence[0].source_name == "travel_policy.md"
    if case["id"] == "u29":
        assert {item.source_type for item in evidence} == {"internal", "web"}
        assert all(
            citation.evidence.source_type == "web" for citation in result.citations
        )
        assert not any(item.errors for item in result.coverage)
    saved = ResearchResult.model_validate_json(
        (run_dir / "result.json").read_text(encoding="utf-8")
    )
    assert saved == result
