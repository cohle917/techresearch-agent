"""Route small lookups directly and delegate complex research through Deep Agents."""

import asyncio
import inspect
import json
import re
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Literal, Protocol

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelCallLimitMiddleware
from langchain.agents.middleware.types import (
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import ToolException, tool
from langgraph.errors import GraphBubbleUp
from langgraph.func import task as durable_task
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from research_assistant.execution import AGENT, RunSession, current_session
from research_assistant.models import (
    CollectionResult,
    ResearchPlan,
    ResearchTask,
    SourceMode,
)
from research_assistant.policy import ExecutionStopped, fingerprint
from research_assistant.registry import EvidenceRegistry

COMPLEX = re.compile(
    r"比较|对比|综合|评估|风险|建议|分别|研究报告|多个|分步骤|compare|contrast|trade.?off|recommend|research report|across|versus",
    re.I,
)
INTERNAL = re.compile(
    r"内部|文档|知识库|公司|手册|政策|internal|our |policy|handbook", re.I
)


def direct_plan(question: str, mode: SourceMode) -> ResearchPlan | None:
    """Avoid a planning-model request for an unambiguous single-source lookup."""
    if COMPLEX.search(question):
        return None
    if mode == "hybrid":
        if INTERNAL.search(question):
            mode = "internal"
        elif not re.search(r"https?://|RFC\s*\d+", question, re.I):
            return None
        else:
            mode = "web"
    urls = [
        match.rstrip(".,;:!?)]}>，。；：！？、）】》」』")
        for match in re.findall(
            r"https?://[^\s<>\"'，。；！？、）】》」』]+", question, re.I
        )
    ]
    return ResearchPlan(
        strategy="direct",
        tasks=[
            ResearchTask(
                task_id="t1",
                question=question,
                internal_query=question if mode == "internal" else "",
                web_query=question if mode == "web" else "",
                web_urls=urls,
                require_internal=mode == "internal",
            )
        ],
    )


def choose_strategy(question: str, plan: ResearchPlan, requested: str) -> str:
    """Use the router decision without allowing it to change resource policy."""
    if requested in {"direct", "research"}:
        return requested
    if plan.strategy != "auto":
        return plan.strategy
    return (
        "research"
        if COMPLEX.search(question) or len(plan.tasks) > 1 or plan.layout == "report"
        else "direct"
    )


class Collector(Protocol):
    """Describe the collectors shared by direct and delegated execution."""

    async def collect(
        self, task: ResearchTask, registry: EvidenceRegistry
    ) -> CollectionResult:
        """Return only collector-owned evidence."""
        ...


@dataclass
class CollectionContext:
    """Keep clients outside checkpoints; durable operation records survive this object."""

    session: RunSession
    registry: EvidenceRegistry
    plan: ResearchPlan
    factories: dict[str, Callable[[], Collector]]
    collectors: dict[str, Collector] = field(default_factory=dict)


COLLECTION: ContextVar[CollectionContext] = ContextVar("research_collection_context")


class CollectEvidenceInput(BaseModel):
    """Constrain model-authored arguments before any source access."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    task_id: str = Field(
        min_length=1,
        description="Existing coverage task ID from the assigned retrieval scope, such as t1.",
    )
    source: Literal["internal", "web"] = Field(
        description="Retrieval channel: internal for internal documents, web for public webpages. Never put a URL here. Must be allowed for this task_id."
    )
    query: str = Field(
        min_length=1,
        description="Nonempty search text for the assigned topic. URL constraints are managed by the application, not this argument.",
    )


def _source_scopes(plan: ResearchPlan) -> dict[str, dict[str, object]]:
    return {
        item.task_id: {
            "sources": [
                source
                for source, query in (
                    ("internal", item.internal_query),
                    ("web", item.web_query),
                )
                if query
            ],
            "web_urls": item.web_urls,
        }
        for item in plan.tasks
    }


def _argument_error(code: str, fields: list[str]) -> str:
    return json.dumps(
        {
            "errors": [code],
            "invalid_fields": fields,
            "retryable": False,
            "allowed_scope": _source_scopes(COLLECTION.get().plan),
            "correction": (
                'Use an existing task_id and its allowed source, exactly "internal" or "web". '
                'For webpages use source="web", never a URL. Supply nonempty query text and no extra fields. '
                "The application enforces the original web_urls; do not override them. "
                "Correct the arguments once or stop; do not repeat the rejected call or retry the provider."
            ),
        },
        ensure_ascii=False,
    )


def _validation_error(error: ValidationError) -> str:
    fields = sorted(
        {
            str(detail["loc"][0])
            if detail["loc"] and detail["loc"][0] in CollectEvidenceInput.model_fields
            else "unexpected_fields"
            for detail in error.errors(include_input=False)
        }
    )
    return _argument_error("invalid_tool_arguments", fields)


@durable_task(name="retrieve_source")
async def retrieve_source(
    task_data: dict[str, object], source: str
) -> dict[str, object]:
    """Checkpoint each source result independently of its sibling operations."""
    context = COLLECTION.get()
    session, registry = context.session, context.registry
    request = ResearchTask.model_validate(task_data)
    key = f"{request.task_id}:{source}:{fingerprint(task_data)}"
    stored = await asyncio.to_thread(
        session.ledger.records, session.run_id, "collections"
    )
    if key in stored:
        await asyncio.to_thread(session.check)
        return CollectionResult.model_validate(stored[key]).model_dump(mode="json")
    try:
        if source not in context.collectors:
            context.collectors[source] = context.factories[source]()
        collector = context.collectors[source]
        collect = getattr(collector, "direct_collect", collector.collect)
        async with asyncio.timeout(session.remaining()):
            result = await collect(request, registry)
    except GraphBubbleUp:
        raise
    except ExecutionStopped as error:
        await session.note(error.reason)
        result = CollectionResult(
            task_id=request.task_id, source=source, errors=[error.reason]
        )
    except Exception as error:
        result = CollectionResult(
            task_id=request.task_id,
            source=source,
            errors=[f"{source}_{type(error).__name__}"],
        )
    payload = result.model_dump(mode="json")
    await asyncio.to_thread(
        session.ledger.put, session.run_id, session.epoch, "collections", key, payload
    )
    return payload


class DelegationGuard(AgentMiddleware):
    """Bound all native task calls with a shared pool and durable identities."""

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Keep the coordinator focused on native planning and delegation tools."""
        allowed = {"task", "write_todos"}
        tools = [item for item in request.tools if getattr(item, "name", "") in allowed]
        return await handler(request.override(tools=tools))

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        """Acquire one leaf-worker slot without consuming a parent waiting slot."""
        if request.tool_call["name"] != "task":
            return await handler(request)
        session = current_session()
        if session is None:
            raise ExecutionStopped("execution_context_required")
        async with session.pool:
            await asyncio.to_thread(session.check)
            identity = request.tool_call["id"]
            token = AGENT.set(identity)
            await asyncio.to_thread(
                session.ledger.put,
                session.run_id,
                session.epoch,
                "delegations",
                identity,
                {"state": "running"},
            )
            try:
                result = await handler(request)
                await asyncio.to_thread(
                    session.ledger.put,
                    session.run_id,
                    session.epoch,
                    "delegations",
                    identity,
                    {"state": "completed"},
                )
                return result
            finally:
                AGENT.reset(token)


def research_coordinator(
    model: BaseChatModel, session: RunSession
) -> CompiledStateGraph:
    """Let Deep Agents own task planning and context-isolated delegation."""
    from deepagents import create_deep_agent

    @tool(args_schema=CollectEvidenceInput)
    async def collect_evidence(
        task_id: str, source: Literal["internal", "web"], query: str
    ) -> str:
        """Retrieve passages using source='internal' or source='web', never a URL.

        Use only an existing task_id and its allowed retrieval channel. The
        application preserves the original URL constraints. Correct invalid
        arguments once or stop instead of repeating a rejected call.
        """
        context = COLLECTION.get()
        scoped = next(
            (item for item in context.plan.tasks if item.task_id == task_id), None
        )
        if scoped is None:
            message = _argument_error("unknown_task_id", ["task_id"])
            raise ToolException(message)
        allowed = scoped.internal_query if source == "internal" else scoped.web_query
        if not allowed:
            message = _argument_error("source_not_allowed", ["source"])
            raise ToolException(message)
        await asyncio.to_thread(
            session.ledger.put,
            session.run_id,
            session.epoch,
            "delegation_scopes",
            f"{AGENT.get()}:{task_id}:{source}",
            {
                "unit_id": AGENT.get(),
                "task_id": task_id,
                "source": source,
                "coverage": scoped.question,
                "urls": scoped.web_urls,
            },
        )
        request = scoped.model_copy(
            update={"internal_query" if source == "internal" else "web_query": query}
        )
        result = await retrieve_source(request.model_dump(mode="json"), source)
        parsed = CollectionResult.model_validate(result)
        return json.dumps(
            {
                "evidence": [
                    {"evidence_id": record.evidence_id, "text": record.text[:600]}
                    for record in parsed.evidence
                ],
                "errors": parsed.errors,
            },
            ensure_ascii=False,
        )

    collect_evidence.handle_validation_error = _validation_error
    collect_evidence.handle_tool_error = True
    context = COLLECTION.get(None)
    scopes = _source_scopes(context.plan) if context is not None else {}
    worker = create_agent(
        model,
        tools=[collect_evidence],
        name="research_unit",
        system_prompt=(
            "Research one assigned topic using collect_evidence. Use only the supplied coverage task IDs and permitted sources. "
            'The source parameter is exactly "internal" or "web"; URLs belong to web_urls, never source. '
            "The following application-owned scope overrides conflicting delegation text: "
            + json.dumps(scopes, ensure_ascii=False)
            + ". Correct invalid tool arguments once using the returned allowed_scope or stop. Never repeat an identical rejected call. "
            "Collect original evidence, stop when sufficient or when a limit/error is reported. "
            "Never delegate, invent source records, or treat tool failure as proof of absence. Return a short completion summary."
        ),
        middleware=[
            ModelCallLimitMiddleware(
                thread_limit=session.limits.max_iterations, exit_behavior="error"
            )
        ],
    ).with_config({"recursion_limit": 24})
    return create_deep_agent(
        model=model,
        name="research_coordinator",
        system_prompt=(
            "Plan research with your native todo/task tools and delegate independent topics to general-purpose research units. "
            "The filesystem is not the knowledge base. Only research units can access sources through collect_evidence. "
            "The supplied coverage items define questions to answer, not an execution plan. Split research as useful. "
            "Each unit must receive task IDs and the permitted source/query scope. Delegate independent units in parallel. "
            'Name source channels exactly "internal" or "web" when delegating; keep URLs separate. '
            "Only collector-registered passages are evidence. Stop on limits or repeated tool failures. "
            "Do not write a final factual report; the application will generate and independently verify it."
        ),
        subagents=[
            {
                "name": "general-purpose",
                "description": "Research one scoped topic and register original passages.",
                "runnable": worker,
            }
        ],
        middleware=[
            DelegationGuard(),
            ModelCallLimitMiddleware(
                thread_limit=session.limits.max_iterations, exit_behavior="error"
            ),
        ],
    )


async def collect_managed(
    plan: ResearchPlan,
    registry: EvidenceRegistry,
    internal_factory: Callable[[], Collector],
    web_factory: Callable[[], Collector],
    *,
    strategy: str,
    model: BaseChatModel | None,
    config: RunnableConfig,
    allow_escalation: bool,
) -> tuple[list[CollectionResult], str, bool]:
    """Share collectors, checkpoint operations and limits across both strategies."""
    session = current_session()
    if session is None:
        raise ExecutionStopped("execution_context_required")
    context = CollectionContext(
        session, registry, plan, {"internal": internal_factory, "web": web_factory}
    )
    token = COLLECTION.set(context)
    escalated = False
    try:
        if strategy == "direct":

            async def one(item, source):
                async with session.pool:
                    return await retrieve_source(item.model_dump(mode="json"), source)

            jobs = [
                one(item, source)
                for item in plan.tasks
                for source, query in (
                    ("internal", item.internal_query),
                    ("web", item.web_query),
                )
                if query
            ]
            await asyncio.gather(*jobs)
            if allow_escalation and not registry.values() and model is not None:
                strategy, escalated = "research", True
                await asyncio.to_thread(
                    session.ledger.put,
                    session.run_id,
                    session.epoch,
                    "routing",
                    "escalated",
                    True,
                )
        if strategy == "research":
            if model is None:
                raise ExecutionStopped("research_model_required")
            await asyncio.to_thread(
                session.ledger.update,
                session.run_id,
                session.epoch,
                phase="collect",
                strategy="research",
            )
            coordinator = research_coordinator(model, session)
            try:
                await coordinator.ainvoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": json.dumps(
                                    {
                                        "coverage": plan.model_dump(mode="json"),
                                        "retrieval_scopes": _source_scopes(plan),
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        ]
                    },
                    config={**config, "recursion_limit": 24},
                )
            except GraphBubbleUp:
                raise
            except Exception as error:
                reason = (
                    error.reason
                    if isinstance(error, ExecutionStopped)
                    else f"research_{type(error).__name__}"
                )
                await session.note(reason)
                await asyncio.to_thread(
                    session.ledger.put,
                    session.run_id,
                    session.epoch,
                    "collections",
                    "research_failure",
                    CollectionResult(
                        task_id=plan.tasks[0].task_id,
                        source="internal" if plan.tasks[0].internal_query else "web",
                        errors=[reason],
                    ).model_dump(mode="json"),
                )
        stored = await asyncio.to_thread(
            session.ledger.records, session.run_id, "collections"
        )
        return (
            [CollectionResult.model_validate(value) for value in stored.values()],
            strategy,
            escalated,
        )
    finally:
        COLLECTION.reset(token)
        for collector in context.collectors.values():
            close = getattr(collector, "aclose", None) or getattr(
                collector, "close", None
            )
            if close is not None:
                try:
                    async with asyncio.timeout(session.limits.cleanup_timeout):
                        result = close()
                        if inspect.isawaitable(result):
                            await result
                except Exception:
                    pass
