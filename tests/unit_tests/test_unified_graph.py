import asyncio
import hashlib
import json
from pathlib import Path

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from langchain_core.tracers.base import BaseTracer
from langgraph.checkpoint.memory import InMemorySaver

from knowledge_agent.models import SourceLocation
from knowledge_agent.quotations import SpanReference
from research_assistant.graph import build_graph
from research_assistant.models import (
    ClaimVerdict,
    CollectionResult,
    InternalEvidence,
    ReportSelection,
    ReportVerification,
    ResearchPlan,
    ResearchTask,
    SelectedReportClaim,
    TaskVerdict,
)
from research_assistant.registry import EvidenceError, EvidenceRegistry


class Collector:
    def __init__(self, snapshot, *, error=False, empty=False, delay=0):
        self.snapshot, self.error, self.empty, self.delay = (
            snapshot,
            error,
            empty,
            delay,
        )
        self.closed = False

    async def collect(self, task, registry):
        await asyncio.sleep(self.delay)
        if self.error:
            raise RuntimeError("api_key=secret-do-not-log")
        records = []
        if not self.empty:
            records = await asyncio.to_thread(self._record, registry)
        return CollectionResult(
            task_id=task.task_id, source="internal", evidence=records
        )

    def _record(self, registry):
        item = InternalEvidence(
            evidence_id="internal:chunk",
            run_id=registry.run_id,
            text=self.snapshot.read_text(),
            source_name=self.snapshot.name,
            snapshot_path=str(self.snapshot),
            content_hash=hashlib.sha256(self.snapshot.read_bytes()).hexdigest(),
            location=SourceLocation(kind="lines", start=1, end=1),
            document_id="doc",
            version_id="v1",
            chunk_id="chunk",
        )
        registry.register(item)
        return [item]

    def close(self):
        self.closed = True


class Tracer(BaseTracer):
    def __init__(self):
        super().__init__()
        self.persisted = []

    def _persist_run(self, run):
        self.persisted.append(run)


@pytest.fixture
def setup(tmp_path):
    snapshot = tmp_path / "source.md"
    snapshot.write_text("本系统目标恢复时间为4小时。", encoding="utf-8")
    collectors = []

    def internal():
        item = Collector(snapshot)
        collectors.append(item)
        return item

    def no_web():
        raise AssertionError("internal mode initialized web collector")

    planner = RunnableLambda(
        lambda _: ResearchPlan(
            tasks=[
                ResearchTask(
                    task_id="model-owned",
                    question="目标恢复时间",
                    internal_query="RTO",
                    require_internal=True,
                )
            ]
        )
    )

    def write(messages):
        data = json.loads(messages[-1].content)
        item = data["evidence"][0]
        return ReportSelection(
            claims=[
                SelectedReportClaim(
                    claim_id="c1",
                    task_id="t1",
                    kind="fact",
                    text="目标恢复时间为4小时。",
                    references=[
                        SpanReference(
                            evidence_id=item["evidence_id"],
                            span_id=item["quote_spans"][0]["span_id"],
                        )
                    ],
                )
            ]
        )

    verifier = RunnableLambda(
        lambda _: ReportVerification(
            claims=[ClaimVerdict(claim_id="c1", supported=True)],
            tasks=[TaskVerdict(task_id="t1", covered=True)],
            conflicts_complete=True,
            conflicts_supported=True,
            has_relevant_answer=True,
        )
    )
    return (
        tmp_path,
        snapshot,
        collectors,
        internal,
        no_web,
        planner,
        RunnableLambda(write),
        verifier,
    )


def input_for(mode="internal"):
    return {
        "messages": [{"role": "user", "content": "目标恢复时间是多少？"}],
        "source_mode": mode,
    }


async def test_success_manifest_report_and_complete_pipeline(setup):
    directory, _, collectors, internal, web, planner, writer, verifier = setup
    graph = build_graph(internal, web, planner, writer, verifier, data_dir=directory)
    result = await graph.ainvoke(input_for())
    assert result["status"] == "answered"
    assert result["citations"][0]["evidence"]["source_type"] == "internal"
    run_dir = directory / "research_runs" / result["run_id"]
    assert (run_dir / "report.md").read_text() == result["answer"]
    assert json.loads((run_dir / "result.json").read_text())["status"] == "answered"
    assert len(json.loads((run_dir / "evidence.json").read_text())) == 1
    assert all(item.closed for item in collectors)


async def test_full_graph_passes_studio_blocking_detector(setup):
    from blockbuster import blockbuster_ctx

    directory, _, _, internal, web, planner, writer, verifier = setup
    graph = build_graph(internal, web, planner, writer, verifier, data_dir=directory)
    with blockbuster_ctx():
        result = await graph.ainvoke(input_for())
    assert result["status"] == "answered" and result["citations"]


async def test_private_graph_blocks_explicit_tracer_and_cross_task_stream(setup):
    directory, _, _, internal, web, planner, writer, verifier = setup
    tracer = Tracer()
    graph = build_graph(internal, web, planner, writer, verifier, data_dir=directory)
    stream = graph.astream(
        input_for(), config={"callbacks": [tracer]}, stream_mode="values"
    )
    values = []
    try:
        while True:
            try:
                values.append(await asyncio.create_task(anext(stream)))
            except StopAsyncIteration:
                break
    finally:
        await asyncio.create_task(stream.aclose())
    assert values[-1]["status"] == "answered"
    assert not tracer.persisted and not tracer.run_map


async def test_opted_in_trace_contains_all_mandatory_nodes(setup):
    directory, _, _, internal, web, planner, writer, verifier = setup
    tracer = Tracer()
    graph = build_graph(
        internal, web, planner, writer, verifier, data_dir=directory, tracing=True
    )
    result = await graph.ainvoke(input_for(), config={"callbacks": [tracer]})
    assert result["status"] == "answered"

    def names(run):
        return {run.name}.union(*(names(child) for child in run.child_runs))

    recorded = set().union(*(names(run) for run in tracer.persisted))
    assert {
        "research_assistant",
        "normalize",
        "plan",
        "collect",
        "draft",
        "check_citations",
        "verify",
        "render",
    } <= recorded


async def test_repeat_turn_cannot_reuse_evidence_and_report(setup):
    directory, snapshot, _, internal, web, planner, writer, verifier = setup
    active = True

    def factory():
        return internal() if active else Collector(snapshot, empty=True)

    graph = build_graph(factory, web, planner, writer, verifier, data_dir=directory)
    graph = graph.copy(update={"checkpointer": InMemorySaver()})
    config = {"configurable": {"thread_id": "two-turns"}}
    first = await graph.ainvoke(input_for(), config=config)
    active = False
    second = await graph.ainvoke(input_for(), config=config)
    assert first["status"] == "answered" and second["status"] == "insufficient"
    assert first["run_id"] != second["run_id"] and not second["citations"]


async def test_concurrent_runs_have_separate_registries(setup):
    directory, _, _, internal, web, planner, writer, verifier = setup
    graph = build_graph(internal, web, planner, writer, verifier, data_dir=directory)
    first, second = await asyncio.gather(
        graph.ainvoke(input_for()), graph.ainvoke(input_for())
    )
    assert first["status"] == second["status"] == "answered"
    assert first["run_id"] != second["run_id"]
    assert first["citations"][0]["evidence"]["run_id"] == first["run_id"]
    assert second["citations"][0]["evidence"]["run_id"] == second["run_id"]


async def test_repeated_forged_drafts_never_publish_report(setup):
    directory, _, _, internal, web, planner, _, verifier = setup
    forged = ReportSelection(
        claims=[
            SelectedReportClaim(
                claim_id="c1",
                task_id="t1",
                kind="fact",
                text="无依据",
                references=[SpanReference(evidence_id="fabricated", span_id="fake")],
            )
        ]
    )
    calls = []

    def write(_):
        calls.append(1)
        return forged

    graph = build_graph(
        internal, web, planner, RunnableLambda(write), verifier, data_dir=directory
    )
    result = await graph.ainvoke(input_for())
    assert result["status"] == "insufficient" and len(calls) == 2
    assert not (directory / "research_runs" / result["run_id"] / "report.md").exists()


async def test_failure_is_distinct_from_missing_material_and_redacted(setup, caplog):
    directory, snapshot, _, _, web, planner, writer, verifier = setup
    graph = build_graph(
        lambda: Collector(snapshot, error=True),
        web,
        planner,
        writer,
        verifier,
        data_dir=directory,
    )
    result = await graph.ainvoke(input_for())
    assert result["status"] == "error" and not result["citations"]
    assert "secret-do-not-log" not in result["answer"] + caplog.text


async def test_timeout_closes_collector(setup):
    directory, snapshot, _, _, web, planner, writer, verifier = setup
    slow = Collector(snapshot, delay=1)
    graph = build_graph(
        lambda: slow,
        web,
        planner,
        writer,
        verifier,
        data_dir=directory,
        timeout_seconds=0.1,
    )
    result = await graph.ainvoke(input_for())
    assert result["status"] == "error" and slow.closed


async def test_cancellation_closes_collectors(setup):
    directory, snapshot, _, _, web, planner, writer, verifier = setup
    entered, finished = asyncio.Event(), asyncio.Event()

    class Blocking(Collector):
        async def collect(self, task, registry):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                finished.set()

    collector = Blocking(snapshot)
    graph = build_graph(
        lambda: collector, web, planner, writer, verifier, data_dir=directory
    )
    worker = asyncio.create_task(graph.ainvoke(input_for()))
    await entered.wait()
    worker.cancel()
    with pytest.raises(asyncio.CancelledError):
        await worker
    assert finished.is_set() and collector.closed


def test_snapshot_damage_and_cross_run_records_fail_closed(setup):
    directory, snapshot, _, internal, _, _, _, _ = setup
    registry = EvidenceRegistry("run-a", directory)
    asyncio.run(
        internal().collect(ResearchTask(task_id="t1", question="RTO"), registry)
    )
    with pytest.raises(EvidenceError, match="wrong_run"):
        EvidenceRegistry("run-b", directory).register(registry.values()[0])
    snapshot.write_text("被篡改")
    with pytest.raises(EvidenceError, match="hash"):
        registry.validate()


@pytest.mark.parametrize("failure", ["parser-error", "missing-result"])
async def test_verifier_parse_error_retries_same_draft_once(setup, failure):
    directory, _, _, internal, web, planner, writer, verifier = setup
    count = 0
    drafts = []
    written = []

    async def write(messages):
        written.append(1)
        return await writer.ainvoke(messages)

    async def flaky(messages):
        nonlocal count
        count += 1
        drafts.append(json.loads(messages[-1].content)["proposed_answer"])
        if count == 1:
            if failure == "missing-result":
                return None
            raise OutputParserException("bad structure")
        return await verifier.ainvoke(messages)

    graph = build_graph(
        internal,
        web,
        planner,
        RunnableLambda(write),
        RunnableLambda(flaky),
        data_dir=directory,
    )
    result = await graph.ainvoke(input_for())
    assert result["status"] == "answered" and count == 2
    assert len(written) == 1 and drafts[0] == drafts[1]


async def test_empty_verifier_records_diagnostics_and_never_publishes(setup):
    from langchain_core.messages import AIMessage

    from knowledge_agent.structured import StructuredOutputInvoker
    from research_assistant.models import ReportVerification

    directory, _, _, internal, web, planner, writer, _ = setup
    verifier = StructuredOutputInvoker(
        RunnableLambda(
            lambda _: {
                "raw": AIMessage(content=""),
                "parsed": None,
                "parsing_error": None,
            }
        ),
        ReportVerification,
    )
    result = await build_graph(
        internal, web, planner, writer, verifier, data_dir=directory
    ).ainvoke(input_for())
    assert result["status"] == "insufficient" and not result["citations"]
    run_dir = directory / "research_runs" / result["run_id"]
    audit = json.loads((run_dir / "verification.json").read_text())
    assert audit["attempts"] == 2 and "empty_structured_response" in audit["feedback"]
    assert len(audit["verification_history"]) == 2
    assert all(
        "empty_structured_response" in item["feedback"]
        for item in audit["verification_history"]
    )
    assert "tool_calls:0" in audit["feedback"] and not (run_dir / "report.md").exists()


async def test_structured_repair_receives_field_error_without_failed_input(setup):
    directory, _, _, internal, web, planner, writer, verifier = setup
    count = 0
    private = "PRIVATE_INPUT_" * 60

    async def write(messages):
        nonlocal count
        count += 1
        if count == 1:
            SpanReference.model_validate(
                {"evidence_id": "internal:chunk", "span_id": "s1", "quote": private}
            )
        payload = json.loads(messages[-1].content)
        assert "quote: extra_forbidden" in payload["validation_failures"]
        assert private not in messages[-1].content
        return await writer.ainvoke(messages)

    graph = build_graph(
        internal, web, planner, RunnableLambda(write), verifier, data_dir=directory
    )
    result = await graph.ainvoke(input_for())
    assert count == 2 and result["status"] == "answered"
    audit = json.loads(
        (
            directory / "research_runs" / result["run_id"] / "verification.json"
        ).read_text()
    )
    assert audit["attempts"] == 2 and not audit["feedback"]
    assert audit["verification"]["has_relevant_answer"] is True


async def test_verifier_transport_failure_does_not_publish_draft(setup):
    directory, _, _, internal, web, planner, writer, _ = setup

    def fail(_):
        raise RuntimeError("credential=private")

    graph = build_graph(
        internal, web, planner, writer, RunnableLambda(fail), data_dir=directory
    )
    result = await graph.ainvoke(input_for())
    assert result["status"] == "error" and not result["citations"]
    assert not (directory / "research_runs" / result["run_id"] / "report.md").exists()


async def test_snapshot_changed_during_semantic_audit_cannot_publish(setup):
    directory, snapshot, _, internal, web, planner, writer, verifier = setup

    async def tamper(messages):
        result = await verifier.ainvoke(messages)
        snapshot.write_text("tampered")
        return result

    graph = build_graph(
        internal, web, planner, writer, RunnableLambda(tamper), data_dir=directory
    )
    result = await graph.ainvoke(input_for())
    assert result["status"] == "error" and not result["citations"]
    assert not (directory / "research_runs" / result["run_id"] / "report.md").exists()


async def test_storage_errors_do_not_escape_or_publish_success(setup, monkeypatch):
    directory, _, _, internal, web, planner, writer, verifier = setup
    original = Path.write_text

    def fail_manifest(path, *args, **kwargs):
        if path.name == "evidence.json":
            raise PermissionError("sensitive-path")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_manifest)
    graph = build_graph(internal, web, planner, writer, verifier, data_dir=directory)
    result = await graph.ainvoke(input_for())
    assert result["status"] == "error" and "sensitive-path" not in result["answer"]


async def test_omitted_mode_on_next_turn_uses_default_hybrid(setup):
    directory, _, _, internal, web, _, writer, verifier = setup
    modes = []

    def planning(messages):
        modes.append(json.loads(messages[-1].content)["source_mode"])
        return ResearchPlan(
            tasks=[
                ResearchTask(
                    task_id="x",
                    question="RTO",
                    internal_query="RTO",
                    require_internal=True,
                )
            ]
        )

    graph = build_graph(
        internal, web, RunnableLambda(planning), writer, verifier, data_dir=directory
    )
    graph = graph.copy(update={"checkpointer": InMemorySaver()})
    config = {"configurable": {"thread_id": "source-default"}}
    await graph.ainvoke(input_for(), config=config)
    request = input_for()
    request.pop("source_mode")
    await graph.ainvoke(request, config=config)
    assert modes == ["internal", "hybrid"]


async def test_hybrid_source_failure_retains_verified_internal_answer(setup):
    directory, _, _, internal, _, _, writer, _ = setup
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                task_id="a",
                question="内部RTO",
                internal_query="RTO",
                require_internal=True,
            ),
            ResearchTask(
                task_id="b",
                question="Public RTO background",
                web_query="recovery time objective",
            ),
        ]
    )

    def failed_web():
        raise RuntimeError("external-service-secret")

    verifier = RunnableLambda(
        lambda _: ReportVerification(
            claims=[ClaimVerdict(claim_id="c1", supported=True)],
            tasks=[
                TaskVerdict(task_id="t1", covered=True),
                TaskVerdict(task_id="t2", covered=False),
            ],
            conflicts_complete=True,
            conflicts_supported=True,
            has_relevant_answer=True,
        )
    )
    graph = build_graph(
        internal,
        failed_web,
        RunnableLambda(lambda _: plan),
        writer,
        verifier,
        data_dir=directory,
    )
    result = await graph.ainvoke(input_for("hybrid"))
    assert result["status"] == "partial" and result["citations"]
    assert result["coverage"][0]["status"] == "answered"
    assert result["coverage"][1]["status"] == "error"
    assert "external-service-secret" not in result["answer"]


async def test_empty_internal_material_and_failed_web_keep_separate_coverage(setup):
    directory, snapshot, _, _, _, _, writer, verifier = setup
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                task_id="a",
                question="内部RTO",
                internal_query="RTO",
                require_internal=True,
            ),
            ResearchTask(
                task_id="b",
                question="Public background",
                web_query="recovery time objective",
            ),
        ]
    )

    def failed_web():
        raise RuntimeError("external-service-secret")

    graph = build_graph(
        lambda: Collector(snapshot, empty=True),
        failed_web,
        RunnableLambda(lambda _: plan),
        writer,
        verifier,
        data_dir=directory,
    )
    result = await graph.ainvoke(input_for("hybrid"))
    assert result["status"] == "error" and not result["citations"]
    assert [item["status"] for item in result["coverage"]] == ["insufficient", "error"]
