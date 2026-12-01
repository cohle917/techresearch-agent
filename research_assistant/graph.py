"""Enforce collection, provenance and semantic audits before publishing reports."""

import asyncio
import inspect
import json
import logging
import os
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Protocol
from uuid import uuid4

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import NotRequired, TypedDict

from knowledge_agent.answering import StructuredInvoker
from knowledge_agent.config import Settings
from knowledge_agent.graph import PrivateKnowledgeGraph
from knowledge_agent.quotations import CitationSelectionError
from knowledge_agent.structured import StructuredOutputError
from research_assistant.execution import current_session, require_session
from research_assistant.models import (
    CollectionResult,
    Coverage,
    ReportDraft,
    ReportVerification,
    ResearchPlan,
    ResearchResult,
    ResearchTask,
    SourceMode,
    UnifiedEvidence,
)
from research_assistant.registry import EvidenceError, EvidenceRegistry

if TYPE_CHECKING:
    from research_assistant.runtime import ExecutionControl

logger = logging.getLogger(__name__)


class Collector(Protocol):
    """Collect evidence without accepting model-supplied source records."""

    async def collect(
        self, task: ResearchTask, registry: EvidenceRegistry
    ) -> CollectionResult:
        """Register successful source passages and return collection outcomes."""
        ...


class ResearchInput(TypedDict):
    """Keep messages compatibility and allow explicit source restriction."""

    messages: Annotated[list[AnyMessage], add_messages]
    source_mode: NotRequired[SourceMode]
    execution_mode: NotRequired[Literal["auto", "direct", "research"]]


class ResearchOutput(TypedDict):
    """Expose only final reports and their source and coverage metadata."""

    messages: Annotated[list[AnyMessage], add_messages]
    run_id: str
    answer: str
    status: Literal["answered", "partial", "insufficient", "error", "conflict"]
    citations: list[dict[str, object]]
    coverage: list[dict[str, object]]
    conflicts: list[dict[str, object]]
    execution: NotRequired[dict[str, object]]
    files: NotRequired[dict[str, object]]


class ResearchState(ResearchInput, ResearchOutput, total=False):
    """Retain run-local evidence and drafts outside the public output schema."""

    question: str
    deadline: float
    plan: ResearchPlan | None
    evidence: list[UnifiedEvidence]
    collections: list[CollectionResult]
    draft: ReportDraft | None
    verification: ReportVerification | None
    feedback: list[str]
    attempts: int
    failure: str
    omitted_claim_ids: list[str]
    omitted_task_ids: list[str]
    verification_history: list[dict[str, object]]
    strategy: str
    escalated: bool
    repairs_used: int
    collection_pass: int


async def _close(collector: Collector) -> None:
    try:
        close = getattr(collector, "aclose", None) or getattr(collector, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result
    except Exception as error:
        logger.warning("research_cleanup_failed error_type=%s", type(error).__name__)


def _run_dir(data_dir: Path, run_id: str) -> Path:
    # Run IDs are program-owned, including on resumed checkpoints.
    if len(run_id) != 32 or any(
        character not in "0123456789abcdef" for character in run_id
    ):
        raise EvidenceError("invalid_run_id")
    return data_dir / "research_runs" / run_id


def _remaining(state: ResearchState) -> float:
    session = current_session()
    if session is not None:
        return session.remaining()
    return max(0, state["deadline"] - time.time())


def _publish(directory: Path, result: ResearchResult) -> None:
    """Prepare both files before publishing the final JSON commit marker."""
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / "result.json"
    result_pending = directory / "result.json.pending"
    result_pending.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    if result.status in {"answered", "partial"}:
        report_pending = directory / "report.md.pending"
        report_pending.write_text(result.answer, encoding="utf-8")
        report_pending.replace(directory / "report.md")
    result_pending.replace(result_path)


def _parse_feedback(error: Exception, stage: str) -> list[str]:
    feedback = [f"invalid_structured_{stage}"]
    if isinstance(error, StructuredOutputError):
        feedback.extend(error.feedback)
    if isinstance(error, ValidationError):
        feedback.extend(
            f"{'.'.join(map(str, item['loc']))}: {item['type']}"
            for item in error.errors(include_input=False, include_url=False)[:8]
        )
    return feedback


def _rejected_answer(feedback: list[str]) -> str:
    if "invalid_structured_verification" in feedback:
        return (
            "独立核验模型未能返回完整的结构化核验结果，重试后仍未通过检查，未发布回答。"
        )
    if "invalid_citation_selection" in feedback:
        return "模型选择的引用片段不属于本轮证据，修复后仍未通过检查，未发布回答。"
    if "quote_not_exact_or_too_long" in feedback:
        return "回答中的部分引用摘录与原文不一致，修复后仍未通过检查，未发布回答。"
    if "claim_not_supported" in feedback:
        return "回答中的部分结论未获得证据支持，修复后仍未通过核验，未发布回答。"
    if any(item.startswith("invalid_structured_") for item in feedback):
        return "模型未能返回可校验的结构化结果，修复后仍未通过检查，请重试。"
    return "现有证据不足，无法发布通过核验的回答。"


def _verification_update(
    state: ResearchState,
    feedback: list[str],
    verification: ReportVerification | None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "attempt": state["attempts"],
        "collection_pass": state.get("collection_pass", 0),
        "feedback": feedback,
    }
    return {
        "feedback": feedback,
        "verification": verification,
        "verification_history": [*state.get("verification_history", []), record],
    }


def _save_collection(
    registry: EvidenceRegistry, results: list[CollectionResult]
) -> None:
    registry.save()
    payload = [
        {
            "task_id": item.task_id,
            "source": item.source,
            "errors": item.errors,
            "evidence_ids": [record.evidence_id for record in item.evidence],
        }
        for item in results
    ]
    (registry.run_dir / "collection.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _private_graph(compiled: CompiledStateGraph) -> CompiledStateGraph:
    attributes = {
        key: value for key, value in vars(compiled).items() if key != "__orig_class__"
    }
    private = PrivateKnowledgeGraph(**attributes)
    for key, value in attributes.items():
        if key.startswith("_"):
            setattr(private, key, value)
    return private


def build_graph(
    internal_factory: Callable[[], Collector],
    web_factory: Callable[[], Collector],
    planner: StructuredInvoker,
    drafter: StructuredInvoker,
    verifier: StructuredInvoker,
    *,
    data_dir: Path,
    tracing: bool = False,
    timeout_seconds: float = 300,
    checkpointer: BaseCheckpointSaver | None = None,
    control: "ExecutionControl | None" = None,
    research_model: BaseChatModel | None = None,
) -> CompiledStateGraph:
    """Create the research graph with per-run collectors and injectable models.

    Args:
        internal_factory: Construct an internal version-scoped collector on demand.
        web_factory: Construct one shared-budget web collector per invocation.
        planner: Produce scoped research tasks without document content.
        drafter: Produce claims and select program-issued source spans.
        verifier: Independently audit every claim and planned task.
        data_dir: Persist run manifests, source snapshots and final reports here.
        tracing: Inherit operator-configured LangSmith tracing when enabled.
        timeout_seconds: Limit work across all nodes in one invocation.
        checkpointer: Inject a durable SDK saver; Agent Server may install its own.
        control: Enable shared task control and accounting at the graph boundary.
        research_model: Guarded model used by native Deep Agents delegation.
    """
    from research_assistant.reporting import (
        citation_errors,
        generate_draft,
        plan_question,
        render_result,
        repair_supported_subset,
        validate_draft,
    )

    def normalize(state: ResearchState) -> dict[str, object]:
        session = current_session()
        question = next(
            (
                message.text.strip()
                for message in reversed(state.get("messages", []))
                if isinstance(message, HumanMessage)
            ),
            "",
        )
        mode = state.get("source_mode", "hybrid")
        failure = (
            "invalid_input"
            if not question or mode not in {"internal", "web", "hybrid"}
            else ""
        )
        return {
            "run_id": session.run_id if session else uuid4().hex,
            "question": question,
            "source_mode": mode,
            "deadline": time.time() + timeout_seconds,
            "plan": None,
            "evidence": [],
            "collections": [],
            "draft": None,
            "verification": None,
            "feedback": [],
            "attempts": 0,
            "failure": failure,
            "omitted_claim_ids": [],
            "omitted_task_ids": [],
            "verification_history": [],
            "answer": "",
            "citations": [],
            "coverage": [],
            "conflicts": [],
            "strategy": "auto",
            "escalated": False,
            "repairs_used": 0,
            "collection_pass": 0,
        }

    async def plan(state: ResearchState) -> dict[str, object]:
        if state["failure"]:
            return {}
        try:
            if control is not None:
                from research_assistant.orchestration import (
                    choose_strategy,
                    direct_plan,
                )

                requested = state.get("execution_mode", "auto")
                candidate = direct_plan(state["question"], state["source_mode"])
                if candidate is not None and requested != "research":
                    return {"plan": candidate, "strategy": "direct"}
            async with asyncio.timeout(min(60, _remaining(state))):
                result = await plan_question(
                    planner, state["question"], state["source_mode"], tracing=tracing
                )
            if control is not None:
                return {
                    "plan": result,
                    "strategy": choose_strategy(state["question"], result, requested),
                }
            return {"plan": result}
        except GraphBubbleUp:
            raise
        except Exception as error:
            logger.warning(
                "research_planning_failed error_type=%s", type(error).__name__
            )
            return {"failure": "planning_failed"}

    async def collect(
        state: ResearchState, config: RunnableConfig
    ) -> dict[str, object]:
        if state["failure"] or state["plan"] is None:
            return {}
        registry = await asyncio.to_thread(
            EvidenceRegistry, state["run_id"], _run_dir(data_dir, state["run_id"])
        )
        if control is not None:
            from research_assistant.orchestration import collect_managed

            upgrading = bool(
                state.get("verification") is not None and state["strategy"] == "direct"
            )
            if upgrading:
                session = require_session()
                await asyncio.to_thread(
                    session.ledger.put,
                    session.run_id,
                    session.epoch,
                    "routing",
                    "escalated",
                    True,
                )
            results, strategy, escalated = await collect_managed(
                state["plan"],
                registry,
                internal_factory,
                web_factory,
                strategy="research" if upgrading else state["strategy"],
                model=research_model,
                config=config,
                allow_escalation=state.get("execution_mode", "auto") == "auto",
            )
            await asyncio.to_thread(_save_collection, registry, results)
            update = {
                "collections": results,
                "evidence": registry.values(),
                "strategy": strategy,
                "escalated": escalated or upgrading,
            }
            if upgrading:
                update.update(
                    draft=None,
                    verification=None,
                    feedback=[],
                    attempts=0,
                    collection_pass=state["collection_pass"] + 1,
                )
            return update
        collectors: dict[str, Collector] = {}
        jobs: list[tuple[ResearchTask, str]] = []
        for task in state["plan"].tasks:
            if task.internal_query and state["source_mode"] != "web":
                jobs.append((task, "internal"))
            if task.web_query and state["source_mode"] != "internal":
                jobs.append((task, "web"))

        async def one(task: ResearchTask, source: str) -> CollectionResult:
            try:
                if source not in collectors:
                    factory = internal_factory if source == "internal" else web_factory
                    collectors[source] = factory()
                return await collectors[source].collect(task, registry)
            except GraphBubbleUp:
                raise
            except Exception as error:
                return CollectionResult(
                    task_id=task.task_id,
                    source=source,
                    errors=[f"{source}_{type(error).__name__}"],
                )

        workers = [asyncio.create_task(one(task, source)) for task, source in jobs]
        try:
            done, pending = (
                await asyncio.wait(workers, timeout=_remaining(state))
                if workers
                else (set(), set())
            )
            for worker in pending:
                worker.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            results = [
                worker.result()
                if worker in done
                else CollectionResult(
                    task_id=task.task_id, source=source, errors=["task_timeout"]
                )
                for (task, source), worker in zip(jobs, workers)
            ]
            await asyncio.to_thread(_save_collection, registry, results)
            return {"collections": results, "evidence": registry.values()}
        except GraphBubbleUp:
            raise
        except Exception as error:
            logger.warning(
                "research_collection_failed error_type=%s", type(error).__name__
            )
            return {"failure": "collection_storage_failed"}
        finally:
            for worker in workers:
                if not worker.done():
                    worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            for collector in collectors.values():
                await _close(collector)

    async def draft(state: ResearchState) -> dict[str, object]:
        if state["failure"] or state["plan"] is None or not state["evidence"]:
            return {}
        if state["attempts"] == 1 and state["feedback"] and state["draft"] is not None:
            if "invalid_structured_verification" in state["feedback"]:
                # A verifier formatting failure does not invalidate the cited draft.
                return {"draft": state["draft"], "attempts": 2, "verification": None}
            candidate = repair_supported_subset(
                state["plan"],
                state["draft"],
                state["evidence"],
                state["verification"],
            )
            if candidate is not None:
                retained = {claim.claim_id for claim in candidate.claims}
                omitted = [
                    claim
                    for claim in state["draft"].claims
                    if claim.claim_id not in retained
                ]
                return {
                    "draft": candidate,
                    "attempts": 2,
                    "verification": None,
                    "omitted_claim_ids": [claim.claim_id for claim in omitted],
                    "omitted_task_ids": sorted({claim.task_id for claim in omitted}),
                }
        try:
            async with asyncio.timeout(min(60, _remaining(state))):
                result = await generate_draft(
                    drafter,
                    state["question"],
                    state["plan"],
                    state["evidence"],
                    state["collections"],
                    draft=state.get("draft"),
                    feedback=state["feedback"],
                    tracing=tracing,
                )
            return {
                "draft": result,
                "attempts": state["attempts"] + 1,
                "verification": None,
            }
        except GraphBubbleUp:
            raise
        except CitationSelectionError as error:
            return {
                "draft": None,
                "feedback": ["invalid_citation_selection", str(error)],
                "attempts": state["attempts"] + 1,
                "verification": None,
            }
        except Exception as error:
            logger.warning("research_draft_failed error_type=%s", type(error).__name__)
            # Malformed model responses can be repaired once; transport failures cannot.
            if isinstance(error, (ValidationError, OutputParserException)):
                return {
                    "draft": None,
                    "feedback": _parse_feedback(error, "draft"),
                    "attempts": state["attempts"] + 1,
                    "verification": None,
                }
            return {"failure": "generation_failed"}

    def check_citations(state: ResearchState) -> dict[str, object]:
        if state["failure"] or state["plan"] is None or state["draft"] is None:
            return {}
        return {
            "feedback": citation_errors(
                state["plan"], state["draft"], state["evidence"]
            ),
            "verification": None,
        }

    async def verify(state: ResearchState) -> dict[str, object]:
        if (
            state["failure"]
            or state["feedback"]
            or state["plan"] is None
            or state["draft"] is None
        ):
            return {}
        try:
            registry = await asyncio.to_thread(
                EvidenceRegistry.load,
                state["run_id"],
                _run_dir(data_dir, state["run_id"]),
            )
            if registry.values() != state["evidence"]:
                raise EvidenceError("evidence_manifest_mismatch")
            async with asyncio.timeout(min(60, _remaining(state))):
                feedback, verification = await validate_draft(
                    verifier,
                    state["question"],
                    state["plan"],
                    state["draft"],
                    registry.values(),
                    tracing=tracing,
                )
            return _verification_update(state, feedback, verification)
        except GraphBubbleUp:
            raise
        except EvidenceError:
            return {"failure": "evidence_integrity_failed"}
        except (ValidationError, OutputParserException) as error:
            return _verification_update(
                state, _parse_feedback(error, "verification"), None
            )
        except Exception as error:
            logger.warning(
                "research_verification_failed error_type=%s", type(error).__name__
            )
            return {"failure": "verification_failed"}

    def next_step(state: ResearchState) -> Literal["draft", "collect", "render"]:
        verification = state.get("verification")
        if isinstance(verification, dict):
            verification = ReportVerification.model_validate(verification)
        if (
            control is not None
            and research_model is not None
            and not state["failure"]
            and not state["feedback"]
            and state.get("execution_mode", "auto") == "auto"
            and state["strategy"] == "direct"
            and not state["escalated"]
            and verification is not None
            and (
                not verification.has_relevant_answer
                or not all(item.covered for item in verification.tasks)
            )
            and _remaining(state) > 0
        ):
            return "collect"
        if (
            not state["failure"]
            and state["feedback"]
            and state["attempts"] < 2
            and state.get("repairs_used", 0) < 1
            and _remaining(state) > 0
        ):
            return "draft"
        return "render"

    def render(state: ResearchState) -> dict[str, object]:
        failure = state["failure"]
        if not failure and state["verification"] is not None:
            try:
                registry = EvidenceRegistry.load(
                    state["run_id"], _run_dir(data_dir, state["run_id"])
                )
                if registry.values() != state["evidence"]:
                    raise EvidenceError("evidence_manifest_mismatch")
            except (OSError, ValueError):
                failure = "evidence_integrity_failed"
        if failure or state["feedback"]:
            result = ResearchResult(
                run_id=state["run_id"],
                status="error" if failure else "insufficient",
                answer="研究或核验服务暂时不可用，请检查配置后重试。"
                if failure
                else _rejected_answer(state["feedback"]),
                coverage=[
                    Coverage(
                        task_id=task.task_id,
                        question=task.question,
                        status="error" if failure else "insufficient",
                        errors=[failure] if failure else [],
                        note="回答草稿未通过核验。" if state["feedback"] else "",
                    )
                    for task in state["plan"].tasks
                ]
                if state["plan"] is not None
                else [],
            )
        elif (
            state["plan"] is not None
            and state["draft"] is not None
            and state["verification"] is not None
        ):
            result = render_result(
                state["run_id"],
                state["plan"],
                state["draft"],
                state["evidence"],
                state["collections"],
                state["verification"],
                omitted_task_ids=state["omitted_task_ids"],
            )
        else:
            failed = any(item.errors for item in state["collections"])
            coverage = (
                [
                    Coverage(
                        task_id=task.task_id,
                        question=task.question,
                        status="error"
                        if any(
                            item.errors and item.task_id == task.task_id
                            for item in state["collections"]
                        )
                        else "insufficient",
                        errors=sorted(
                            {
                                error
                                for item in state["collections"]
                                if item.task_id == task.task_id
                                for error in item.errors
                            }
                        ),
                    )
                    for task in state["plan"].tasks
                ]
                if state["plan"] is not None
                else []
            )
            result = ResearchResult(
                run_id=state["run_id"],
                status="error" if failed else "insufficient",
                answer="取证服务不可用，未能获得可核验材料。"
                if failed
                else "现有材料不足，无法回答这个问题。",
                coverage=coverage,
            )
        directory = _run_dir(data_dir, state["run_id"])
        try:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "verification.json").write_text(
                json.dumps(
                    {
                        "attempts": state["attempts"],
                        "repairs_used": state.get("repairs_used", 0),
                        "collection_pass": state.get("collection_pass", 0),
                        "feedback": state["feedback"],
                        "failure": failure,
                        "omitted_claim_ids": state["omitted_claim_ids"],
                        "omitted_task_ids": state["omitted_task_ids"],
                        "verification_history": state.get("verification_history", []),
                        "verification": state["verification"].model_dump()
                        if state["verification"] is not None
                        else None,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            session = current_session()
            if session is None:
                _publish(directory, result)
        except OSError as error:
            logger.warning(
                "research_persistence_failed error_type=%s", type(error).__name__
            )
            result = ResearchResult(
                run_id=state["run_id"],
                status="error",
                answer="研究结果无法保存，请检查本地数据目录后重试。",
            )
        payload = result.model_dump(mode="json")
        session = current_session()
        if session is not None and control is not None:
            execution = session.ledger.status(session.run_id)
            execution["state"] = "failed" if result.status == "error" else "completed"
            if not execution["reason"]:
                execution["reason"] = {
                    "error": failure or "collection_failed",
                    "insufficient": "insufficient_evidence",
                    "partial": "partial_coverage",
                }.get(result.status, "")
            payload["execution"] = execution
            if control.entry == "knowledge":
                payload["citations"] = [
                    {
                        "number": citation.number,
                        "evidence_id": citation.evidence.evidence_id.removeprefix(
                            "internal:"
                        ),
                        "document_id": citation.evidence.document_id,
                        "version_id": citation.evidence.version_id,
                        "source_name": citation.evidence.source_name,
                        "snapshot_path": citation.evidence.snapshot_path,
                        "location": citation.evidence.location.model_dump(mode="json"),
                        "quote": citation.quote,
                    }
                    for citation in result.citations
                    if citation.evidence.source_type == "internal"
                ]
                if result.conflicts and result.status in {"answered", "partial"}:
                    payload["status"] = "conflict"
                elif result.status == "partial":
                    payload["status"] = "answered"
            if control.entry == "research" and result.status in {"answered", "partial"}:
                timestamp = datetime.now(UTC).isoformat()
                payload["files"] = {
                    "/final_report.md": {
                        "content": result.answer.splitlines(),
                        "created_at": timestamp,
                        "modified_at": timestamp,
                    }
                }
            # Publication is the commit point. A later cancel returns completed,
            # while a cancel committed before this transaction fences publication.
            with session.ledger.transaction() as connection:
                session.ledger.check(connection, session.run_id, session.epoch)
                _publish(directory, result)
                connection.execute(
                    "UPDATE runs SET state=?,reason=?,result_json=? WHERE run_id=?",
                    (
                        execution["state"],
                        execution["reason"],
                        json.dumps(payload, ensure_ascii=False),
                        session.run_id,
                    ),
                )
        return {
            **payload,
            "source_mode": "hybrid",
            "execution_mode": "auto",
            "messages": [
                AIMessage(content=result.answer, id=f"research:{state['run_id']}")
            ],
        }

    def guarded(name, node):
        if control is None:
            return node
        if inspect.iscoroutinefunction(node):

            async def asynchronous(state, config: RunnableConfig):
                session = require_session()
                await asyncio.to_thread(session.check)
                await asyncio.to_thread(
                    session.ledger.update,
                    session.run_id,
                    session.epoch,
                    phase=name,
                    strategy=state.get("strategy", ""),
                )
                with session.phase(
                    name,
                    str(
                        config.get("configurable", {}).get(
                            "__pregel_task_id",
                            config.get("metadata", {}).get("langgraph_step", ""),
                        )
                    ),
                ):
                    hydrated = hydrate(state)
                    update = (
                        await node(hydrated, config)
                        if name == "collect"
                        else await node(hydrated)
                    )
                    if (
                        name == "draft"
                        and state.get("attempts", 0) > 0
                        and state.get("feedback")
                    ):
                        update["repairs_used"] = state.get("repairs_used", 0) + 1
                    return serialize(update)

            return asynchronous

        def synchronous(state, config: RunnableConfig):
            session = require_session()
            session.check()
            session.ledger.update(
                session.run_id,
                session.epoch,
                phase=name,
                strategy=state.get("strategy", ""),
            )
            with session.phase(
                name,
                str(
                    config.get("configurable", {}).get(
                        "__pregel_task_id",
                        config.get("metadata", {}).get("langgraph_step", ""),
                    )
                ),
            ):
                return serialize(node(hydrate(state)))

        return synchronous

    def hydrate(state):
        state = dict(state)
        state.setdefault("collection_pass", 0)
        state.setdefault("repairs_used", 0)
        for key, schema in (
            ("plan", ResearchPlan),
            ("draft", ReportDraft),
            ("verification", ReportVerification),
        ):
            if isinstance(state.get(key), dict):
                state[key] = schema.model_validate(state[key])
        if state.get("evidence"):
            state["evidence"] = TypeAdapter(list[UnifiedEvidence]).validate_python(
                state["evidence"]
            )
        if state.get("collections"):
            state["collections"] = TypeAdapter(list[CollectionResult]).validate_python(
                state["collections"]
            )
        return state

    def serialize(update):
        def value(item):
            if isinstance(item, BaseModel) and not isinstance(item, BaseMessage):
                # LangChain messages have their own safe registered serializer.
                return item.model_dump(mode="json")
            if isinstance(item, list):
                return [value(record) for record in item]
            return item

        return {key: value(item) for key, item in update.items()}

    builder = StateGraph(
        ResearchState, input_schema=ResearchInput, output_schema=ResearchOutput
    )
    for name, node in (
        ("normalize", normalize),
        ("plan", plan),
        ("collect", collect),
        ("draft", draft),
        ("check_citations", check_citations),
        ("verify", verify),
        ("render", render),
    ):
        builder.add_node(name, guarded(name, node))
    builder.add_edge(START, "normalize")
    builder.add_edge("normalize", "plan")
    builder.add_edge("plan", "collect")
    builder.add_edge("collect", "draft")
    builder.add_edge("draft", "check_citations")
    builder.add_edge("check_citations", "verify")
    builder.add_conditional_edges("verify", next_step)
    builder.add_edge("render", END)
    compiled = builder.compile(
        name="research_assistant", debug=False, checkpointer=checkpointer
    )
    if control is not None:
        from research_assistant.runtime import controlled_graph

        return controlled_graph(compiled, control, tracing=tracing)
    return compiled if tracing else _private_graph(compiled)


def build_default_graph(
    settings: Settings,
    *,
    tavily_api_key: str | None = None,
    tracing: bool | None = None,
    control: "ExecutionControl | None" = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Create production collectors without requiring unused source credentials."""
    from research_assistant.execution import BudgetedChatOpenAI
    from research_assistant.internal import InternalCollector
    from research_assistant.policy import fingerprint
    from research_assistant.reporting import create_models
    from research_assistant.runtime import ExecutionControl
    from research_assistant.web import WebCollector

    control = control or ExecutionControl(
        settings.data_dir, model_name=settings.deepseek_model
    )
    control.model_name = settings.deepseek_model
    control.configuration = fingerprint(
        {
            "model": settings.deepseek_model,
            "base_url": settings.deepseek_base_url,
            "collection": settings.qdrant_collection,
            "qdrant_url": settings.qdrant_url,
            "embedding_model": settings.embedding_model,
        }
    )
    model = BudgetedChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=0,
        timeout=httpx.Timeout(45, connect=10),
        max_retries=0,
        disable_streaming=True,
        use_responses_api=False,
        extra_body={"thinking": {"type": "disabled"}},
    )
    control.models.append(model)
    planner, drafter, verifier = create_models(settings, model=model)

    def web_factory() -> Collector:
        # Tavily and its credentials are not touched by internal-only invocations.
        from tavily import AsyncTavilyClient

        client = AsyncTavilyClient(
            api_key=tavily_api_key or os.getenv("TAVILY_API_KEY")
        )
        return WebCollector(model=model, search_client=client, require_execution=True)

    return build_graph(
        lambda: InternalCollector(settings, require_execution=True),
        web_factory,
        planner,
        drafter,
        verifier,
        data_dir=settings.data_dir,
        tracing=settings.knowledge_tracing if tracing is None else tracing,
        control=control,
        checkpointer=checkpointer,
        research_model=model,
    )


def build_entry_graph(entry: str = "research_assistant") -> CompiledStateGraph:
    """Read local configuration and construct one controlled server entry."""
    from research_assistant.runtime import ExecutionControl

    settings = Settings.from_env()
    control = ExecutionControl(
        settings.data_dir, entry=entry, model_name=settings.deepseek_model
    )
    return build_default_graph(settings, control=control)


async def make_graph(config: RunnableConfig) -> CompiledStateGraph:
    """Expose the unified graph through the existing LangGraph development server."""
    del config
    return await asyncio.to_thread(build_entry_graph)
