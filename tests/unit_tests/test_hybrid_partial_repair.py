"""Exercise safe partial recovery through the real graph and source registry."""

import hashlib
import json

import pytest
from langchain_core.runnables import RunnableLambda

from knowledge_agent.models import SourceLocation
from knowledge_agent.quotations import SpanReference
from research_assistant.graph import build_graph
from research_assistant.models import (
    ClaimVerdict,
    CollectionResult,
    InternalEvidence,
    ReportConflict,
    ReportSelection,
    ReportVerification,
    ResearchPlan,
    ResearchTask,
    SelectedReportClaim,
    TaskVerdict,
    WebEvidence,
)


class HybridCase:
    def __init__(
        self, directory, *, bad_selection=False, conflict=False, extra_web=False
    ):
        self.directory = directory
        self.bad_selection = bad_selection
        self.conflict = conflict
        self.extra_web = extra_web
        self.writer_calls = []
        self.verifier_calls = []
        self.internal_text = "本系统目标恢复时间为4小时。"
        self.web_text = "Recovery time objectives depend on business requirements."
        self.snapshot = directory / "internal.md"
        self.snapshot.write_text(self.internal_text, encoding="utf-8")

    async def internal(self, task, registry):
        item = InternalEvidence(
            evidence_id="internal:good",
            run_id=registry.run_id,
            text=self.internal_text,
            source_name="internal.md",
            snapshot_path=str(self.snapshot),
            content_hash=hashlib.sha256(self.snapshot.read_bytes()).hexdigest(),
            location=SourceLocation(kind="lines", start=1, end=1),
            document_id="document",
            version_id="v1",
            chunk_id="good",
        )
        registry.register(item)
        return CollectionResult(
            task_id=task.task_id, source="internal", evidence=[item]
        )

    async def web(self, task, registry):
        registry.run_dir.mkdir(parents=True, exist_ok=True)
        snapshot = registry.run_dir / "source.md"
        raw = registry.run_dir / "source.raw"
        snapshot.write_text(self.web_text, encoding="utf-8")
        raw.write_bytes(self.web_text.encode())
        item = WebEvidence(
            evidence_id="web:context",
            run_id=registry.run_id,
            text=self.web_text,
            source_name="Public recovery guidance",
            snapshot_path=str(snapshot),
            content_hash=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
            location=SourceLocation(kind="lines", start=1, end=1),
            url="https://example.org/recovery",
            fetched_at="2026-10-26T00:00:00Z",
            raw_snapshot_path=str(raw),
            raw_content_hash=hashlib.sha256(raw.read_bytes()).hexdigest(),
        )
        registry.register(item)
        return CollectionResult(task_id=task.task_id, source="web", evidence=[item])

    @staticmethod
    def plan(_):
        return ResearchPlan(
            tasks=[
                ResearchTask(
                    task_id="internal",
                    question="内部目标恢复时间是多少？",
                    internal_query="RTO",
                    require_internal=True,
                ),
                ResearchTask(
                    task_id="public",
                    question="公开资料如何确定恢复目标？",
                    web_query="recovery time objective business requirements",
                ),
            ]
        )

    def write(self, messages):
        self.writer_calls.append(json.loads(messages[-1].content))
        spans = {
            item["evidence_id"]: item["quote_spans"][0]["span_id"]
            for item in self.writer_calls[-1]["evidence"]
        }
        bad = SelectedReportClaim(
            claim_id="bad-web",
            task_id="t2",
            kind="fact",
            text="所有系统的恢复目标都固定为一分钟。",
            references=[
                SpanReference(
                    evidence_id="web:context",
                    span_id="invented-span"
                    if self.bad_selection
                    else spans["web:context"],
                )
            ],
        )
        good = SelectedReportClaim(
            claim_id="good-internal",
            task_id="t1",
            kind="fact",
            text="本系统目标恢复时间为4小时。",
            references=[
                SpanReference(
                    evidence_id="internal:good", span_id=spans["internal:good"]
                )
            ],
        )
        claims = [bad, good]
        if self.extra_web:
            claims.append(
                SelectedReportClaim(
                    claim_id="good-web",
                    task_id="t2",
                    kind="fact",
                    text="公开资料说明恢复时间目标取决于业务需求。",
                    references=[
                        SpanReference(
                            evidence_id="web:context", span_id=spans["web:context"]
                        )
                    ],
                )
            )
        return ReportSelection(
            claims=claims,
            conflicts=[
                ReportConflict(
                    claim_ids=["good-internal", "bad-web"],
                    explanation="两个来源对本系统的目标恢复时间存在分歧。",
                )
            ]
            if self.conflict
            else [],
        )

    def verify(self, messages):
        payload = json.loads(messages[-1].content)
        self.verifier_calls.append(payload)
        claims = payload["proposed_answer"]["claims"]
        return ReportVerification(
            claims=[
                ClaimVerdict(
                    claim_id=claim["claim_id"],
                    supported=claim["claim_id"] != "bad-web",
                    reason="原文未提出统一的一分钟目标。"
                    if claim["claim_id"] == "bad-web"
                    else "",
                )
                for claim in claims
            ],
            tasks=[
                TaskVerdict(task_id="t1", covered=True),
                TaskVerdict(task_id="t2", covered=self.extra_web),
            ],
            conflicts_complete=True,
            conflicts_supported=not self.conflict,
            has_relevant_answer=True,
        )

    def graph(self, *, verify=None):
        class Collector:
            def __init__(self, collect):
                self.collect = collect

        return build_graph(
            lambda: Collector(self.internal),
            lambda: Collector(self.web),
            RunnableLambda(self.plan),
            RunnableLambda(self.write),
            RunnableLambda(verify or self.verify),
            data_dir=self.directory,
        )

    async def run(self, *, verify=None):
        return await self.graph(verify=verify).ainvoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": "内部恢复时间是多少，公开资料如何确定恢复目标？",
                    }
                ],
                "source_mode": "hybrid",
            }
        )

    def audit(self, result):
        return json.loads(
            (
                self.directory
                / "research_runs"
                / result["run_id"]
                / "verification.json"
            ).read_text(encoding="utf-8")
        )


async def test_hybrid_preserves_good_claim_after_semantic_repair(tmp_path):
    case = HybridCase(tmp_path)
    result = await case.run()

    assert result["status"] == "partial"
    assert "4小时" in result["answer"] and "一分钟" not in result["answer"]
    assert "部分结论未通过核验，已省略。" in result["answer"]
    assert [item["status"] for item in result["coverage"]] == [
        "answered",
        "insufficient",
    ]
    assert len(result["citations"]) == 1
    assert result["citations"][0]["number"] == 1
    assert result["citations"][0]["evidence"]["evidence_id"] == "internal:good"
    assert len(case.writer_calls) == 1
    assert len(case.verifier_calls) == 2
    final_payload = case.verifier_calls[-1]
    assert [
        item["claim_id"] for item in final_payload["proposed_answer"]["claims"]
    ] == ["good-internal"]
    assert {item["evidence_id"] for item in final_payload["evidence"]} == {
        "internal:good",
        "web:context",
    }
    audit = case.audit(result)
    assert audit["attempts"] == 2
    assert audit["omitted_claim_ids"] == ["bad-web"]
    assert audit["omitted_task_ids"] == ["t2"]


async def test_omitted_claim_for_covered_task_keeps_partial_and_continuous_numbers(
    tmp_path,
):
    case = HybridCase(tmp_path, extra_web=True)
    result = await case.run()

    assert result["status"] == "partial"
    assert [item["number"] for item in result["citations"]] == [1, 2]
    assert [item["status"] for item in result["coverage"]] == [
        "answered",
        "insufficient",
    ]
    assert len(case.writer_calls) == 1 and len(case.verifier_calls) == 2
    assert case.audit(result)["verification"]["tasks"][1]["covered"] is True


@pytest.mark.parametrize("failure", ["unsupported", "transport", "omitted-conflict"])
async def test_repaired_candidate_must_pass_final_independent_audit(tmp_path, failure):
    case = HybridCase(tmp_path)

    def verify(messages):
        report = case.verify(messages)
        if len(case.verifier_calls) == 2:
            if failure == "transport":
                raise RuntimeError("verification service unavailable")
            if failure == "omitted-conflict":
                report.conflicts_complete = False
            else:
                report.claims[0].supported = False
                report.claims[0].reason = "保留结论也没有获得证据支持。"
        return report

    result = await case.run(verify=verify)
    assert result["status"] == ("error" if failure == "transport" else "insufficient")
    assert not result["citations"]
    assert len(case.writer_calls) == 1 and len(case.verifier_calls) == 2
    assert case.audit(result)["attempts"] == 2
    assert not (tmp_path / "research_runs" / result["run_id"] / "report.md").exists()


@pytest.mark.parametrize("bad_selection", [True, False])
async def test_conflict_participant_cannot_be_automatically_removed(
    tmp_path, bad_selection
):
    case = HybridCase(tmp_path, conflict=True, bad_selection=bad_selection)
    result = await case.run()

    assert result["status"] == "insufficient" and not result["citations"]
    assert len(case.writer_calls) == 2
    assert case.audit(result)["attempts"] == 2
    assert not case.audit(result)["omitted_claim_ids"]
    assert not (tmp_path / "research_runs" / result["run_id"] / "report.md").exists()


async def test_invalid_span_selection_is_repaired_once_and_never_guessed(tmp_path):
    case = HybridCase(tmp_path, bad_selection=True)
    result = await case.run()
    assert result["status"] == "insufficient" and not result["citations"]
    assert len(case.writer_calls) == 2 and not case.verifier_calls
    assert case.writer_calls[1]["validation_failures"] == [
        "invalid_citation_selection",
        "unknown_span_id",
    ]
    assert not case.audit(result)["omitted_claim_ids"]


@pytest.mark.parametrize(
    "web_text",
    [
        "**Encrypt backups**: [Encrypt all backup data](https://example.org/encrypt) at rest and in transit.",
        "| **Test restores** | Verify recoverability monthly | All tiers |",
    ],
)
async def test_formatted_web_evidence_keeps_supported_claims_without_pruning(
    tmp_path, web_text
):
    class FormattedCase(HybridCase):
        def write(self, messages):
            selection = super().write(messages)
            selection.claims[0].text = "公开资料给出备份防护或恢复验证建议。"
            return selection

        def verify(self, messages):
            report = super().verify(messages)
            for claim in report.claims:
                claim.supported, claim.reason = True, ""
            for task in report.tasks:
                task.covered = True
            return report

    case = FormattedCase(tmp_path)
    case.web_text = web_text
    result = await case.run()
    assert result["status"] == "answered"
    assert [item["quote"] for item in result["citations"]] == [
        web_text,
        case.internal_text,
    ]
    assert len(case.writer_calls) == len(case.verifier_calls) == 1
    assert case.audit(result)["attempts"] == 1
    assert case.audit(result)["omitted_claim_ids"] == []


async def test_invalid_selection_can_be_reselected_without_discarding_good_claim(
    tmp_path,
):
    class ReselectedCase(HybridCase):
        def write(self, messages):
            selection = super().write(messages)
            selection.claims[0].text = "公开资料说明恢复目标取决于业务需求。"
            if len(self.writer_calls) == 2:
                item = next(
                    item
                    for item in self.writer_calls[-1]["evidence"]
                    if item["source_type"] == "web"
                )
                selection.claims[0].references[0].span_id = item["quote_spans"][0][
                    "span_id"
                ]
            return selection

        def verify(self, messages):
            report = super().verify(messages)
            for claim in report.claims:
                claim.supported, claim.reason = True, ""
            for task in report.tasks:
                task.covered = True
            return report

    case = ReselectedCase(tmp_path, bad_selection=True)
    result = await case.run()
    assert result["status"] == "answered" and len(result["citations"]) == 2
    assert len(case.writer_calls) == 2 and len(case.verifier_calls) == 1
    assert not case.audit(result)["omitted_claim_ids"]


@pytest.mark.parametrize("failure", ["incomplete-verdict", "omitted-conflict"])
async def test_global_verification_failure_does_not_trigger_claim_pruning(
    tmp_path, failure
):
    case = HybridCase(tmp_path)

    def verify(messages):
        report = case.verify(messages)
        if failure == "incomplete-verdict":
            report.claims = []
        else:
            report.conflicts_complete = False
        return report

    result = await case.run(verify=verify)

    assert result["status"] == "insufficient" and not result["citations"]
    assert len(case.writer_calls) == 2 and len(case.verifier_calls) == 2
    assert not case.audit(result)["omitted_claim_ids"]
    assert not (tmp_path / "research_runs" / result["run_id"] / "report.md").exists()
