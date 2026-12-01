"""Expose an isolated retrieval, generation, validation and rendering graph."""

import asyncio
import logging
from collections.abc import (
    AsyncGenerator,
    AsyncIterator,
    Awaitable,
    Generator,
    Iterator,
)
from contextlib import aclosing, contextmanager
from contextvars import copy_context
from typing import Annotated, Literal, Protocol, TypeVar

from langchain_core.callbacks import BaseCallbackManager
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tracers.event_stream import _AstreamEventsCallbackHandler
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context
from pydantic import ValidationError
from typing_extensions import TypedDict

from knowledge_agent.answering import (
    StructuredInvoker,
    error_result,
    generate_draft,
    insufficient_result,
    render_answer,
    validate_draft,
)
from knowledge_agent.models import Draft, Evidence
from knowledge_agent.quotations import CitationSelectionError
from knowledge_agent.structured import StructuredOutputError

logger = logging.getLogger(__name__)
StreamResult = TypeVar("StreamResult")


class SearchRepository(Protocol):
    """Read the currently active document versions from persistent storage."""

    def search(self, query: str, *, limit: int = 8) -> list[Evidence]:
        """Return authoritative evidence attached to original source positions."""
        ...


class KnowledgeInput(TypedDict):
    """Keep the existing LangGraph messages input convention."""

    messages: Annotated[list[AnyMessage], add_messages]


class KnowledgeOutput(KnowledgeInput):
    """Expose only the final answer and renderer-owned citations."""

    answer: str
    citations: list[dict[str, object]]
    status: Literal["answered", "insufficient", "conflict", "error"]


class KnowledgeState(KnowledgeOutput, total=False):
    """Keep retrieval and draft data internal to this single question."""

    question: str
    evidence: list[Evidence]
    draft: Draft | None
    feedback: list[str]
    attempts: int
    failed: bool


def _private_config(config: RunnableConfig | None) -> RunnableConfig:
    callbacks = (config or {}).get("callbacks") or []
    handlers = (
        callbacks.handlers if isinstance(callbacks, BaseCallbackManager) else callbacks
    )
    # The built-in event-stream handler delivers events to the requesting local
    # client; retaining only this exact type keeps the server's v2 events API
    # functional without retaining network tracers or caller-defined callbacks.
    local_events = [
        handler
        for handler in handlers
        if type(handler) is _AstreamEventsCallbackHandler
    ]
    return {**(config or {}), "callbacks": local_events}


@contextmanager
def _private_execution() -> Iterator[None]:
    # A caller's callback manager can contain an explicitly configured tracer,
    # which LANGSMITH_TRACING=false alone does not disable. Clear inheritance as
    # well as explicit callbacks before Pregel emits its root input event.
    token = var_child_runnable_config.set(None)
    try:
        with tracing_context(enabled=False, parent=False):
            yield
    finally:
        var_child_runnable_config.reset(token)


def _private_stream(iterator: Iterator[object]) -> Generator[object]:
    with _private_execution():
        yield from iterator


def _context_stream(iterator: Iterator[object]) -> Generator[object]:
    # A consumer may resume or close the generator in a different Context.
    # Keep every advance and cleanup in the same isolated Context instead.
    context = copy_context()
    stream = _private_stream(iterator)
    try:
        while True:
            try:
                item = context.run(next, stream)
            except StopIteration:
                return
            yield item
    finally:
        context.run(stream.close)


async def _private_astream(iterator: AsyncGenerator[object]) -> AsyncGenerator[object]:
    with _private_execution():
        async with aclosing(iterator):
            async for item in iterator:
                yield item


async def _await_stream(result: Awaitable[StreamResult]) -> StreamResult:
    return await result


async def _context_astream(iterator: AsyncGenerator[object]) -> AsyncGenerator[object]:
    # Studio advances a stream using a new task for each item. An explicit
    # Context is reused rather than copied again by each asyncio task.
    context = copy_context()
    stream = _private_astream(iterator)
    try:
        while True:
            try:
                item = await asyncio.create_task(
                    _await_stream(anext(stream)), context=context
                )
            except StopAsyncIteration:
                return
            yield item
    finally:
        await asyncio.create_task(_await_stream(stream.aclose()), context=context)


class PrivateKnowledgeGraph(CompiledStateGraph):
    """Disable content tracing at the graph execution boundary.

    This remains a `CompiledStateGraph`, so the LangGraph development server can
    install its normal checkpointer. Stream results still reach the requesting
    local client. Caller-supplied tracers are deliberately ignored. A separately
    traced wrapper around this graph is outside this execution boundary and must
    also avoid recording its own inputs and outputs.
    """

    def __init__(self, **kwargs: object) -> None:
        """Keep privacy safeguards when the server copies or configures a graph."""
        configured = kwargs.get("config")
        kwargs["config"] = _private_config(
            configured if isinstance(configured, dict) else None
        )
        kwargs["debug"] = False
        super().__init__(**kwargs)

    def stream(
        self,
        input: dict[str, object] | None,
        config: RunnableConfig | None = None,
        **kwargs: object,
    ) -> Iterator[object]:
        """Suppress callbacks before synchronous execution emits any inputs."""
        kwargs.update(debug=False, print_mode=())
        yield from _context_stream(
            super().stream(input, _private_config(config), **kwargs)
        )

    async def astream(
        self,
        input: dict[str, object] | None,
        config: RunnableConfig | None = None,
        **kwargs: object,
    ) -> AsyncIterator[object]:
        """Suppress callbacks before asynchronous execution emits any inputs."""
        kwargs.update(debug=False, print_mode=())
        async with aclosing(
            _context_astream(super().astream(input, _private_config(config), **kwargs))
        ) as stream:
            async for chunk in stream:
                yield chunk


def _question(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text.strip()
    return ""


def build_graph(
    repository: SearchRepository,
    draft_model: StructuredInvoker,
    verifier_model: StructuredInvoker,
    *,
    tracing: bool = False,
) -> CompiledStateGraph:
    """Build the graph with explicit storage and model dependencies.

    Args:
        repository: Search interface scoped to current document versions.
        draft_model: Structured answer generation runnable.
        verifier_model: Independent structured support-verification runnable.
        tracing: Allow graph and model traces under the existing LangSmith configuration.
    """

    async def retrieve(state: KnowledgeState) -> dict[str, object]:
        question = _question(state.get("messages", []))
        reset: dict[str, object] = {
            "question": question,
            "evidence": [],
            "draft": None,
            "feedback": [],
            "attempts": 0,
            "failed": False,
        }
        if not question:
            return reset
        try:
            reset["evidence"] = await asyncio.to_thread(
                repository.search, question, limit=8
            )
        except Exception as error:
            logger.warning(
                "knowledge_retrieval_failed error_type=%s", type(error).__name__
            )
            reset["failed"] = True
        return reset

    async def generate(state: KnowledgeState) -> dict[str, object]:
        if state["failed"] or not state["evidence"]:
            return {}
        try:
            draft = await generate_draft(
                draft_model,
                state["question"],
                state["evidence"],
                draft=state.get("draft"),
                feedback=state["feedback"],
                tracing=tracing,
            )
            return {"draft": draft, "attempts": state["attempts"] + 1}
        except CitationSelectionError as error:
            return {
                "draft": None,
                "feedback": ["invalid_citation_selection", str(error)],
                "attempts": state["attempts"] + 1,
            }
        except StructuredOutputError as error:
            return {
                "draft": None,
                "feedback": ["invalid_structured_response", *error.feedback],
                "attempts": state["attempts"] + 1,
            }
        except (ValidationError, OutputParserException):
            return {
                "draft": None,
                "feedback": ["invalid_structured_response"],
                "attempts": state["attempts"] + 1,
            }
        except Exception as error:
            logger.warning(
                "knowledge_generation_failed error_type=%s", type(error).__name__
            )
            return {"failed": True}

    async def validate(state: KnowledgeState) -> dict[str, object]:
        draft = state.get("draft")
        if state["failed"] or not state["evidence"] or draft is None:
            return {}
        try:
            feedback = await validate_draft(
                verifier_model,
                state["question"],
                draft,
                state["evidence"],
                tracing=tracing,
            )
            return {"feedback": feedback}
        except (ValidationError, OutputParserException):
            return {"feedback": ["invalid_semantic_verification"]}
        except Exception as error:
            logger.warning(
                "knowledge_verification_failed error_type=%s", type(error).__name__
            )
            return {"failed": True}

    def next_step(state: KnowledgeState) -> Literal["generate", "render"]:
        if not state["failed"] and state["feedback"] and state["attempts"] < 2:
            return "generate"
        return "render"

    def render(state: KnowledgeState) -> dict[str, object]:
        draft = state.get("draft")
        if state["failed"]:
            result = error_result()
        elif state["feedback"] or draft is None:
            result = insufficient_result()
        else:
            result = render_answer(draft, state["evidence"])
        return {
            "messages": [AIMessage(content=result.answer)],
            "answer": result.answer,
            "citations": [item.model_dump(mode="json") for item in result.citations],
            "status": result.status,
        }

    builder = StateGraph(
        KnowledgeState, input_schema=KnowledgeInput, output_schema=KnowledgeOutput
    )
    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)
    builder.add_node("validate", validate)
    builder.add_node("render", render)
    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", "validate")
    builder.add_conditional_edges("validate", next_step)
    builder.add_edge("render", END)
    compiled = builder.compile(name="knowledge", debug=False)
    if tracing:
        return compiled
    # Use Pregel's own copy convention to preserve the compiled graph type and
    # server compatibility while installing the private execution boundary.
    attributes = {
        key: value for key, value in vars(compiled).items() if key != "__orig_class__"
    }
    private = PrivateKnowledgeGraph(**attributes)
    for key, value in attributes.items():
        if key.startswith("_"):
            setattr(private, key, value)
    return private


async def make_graph(config: RunnableConfig) -> CompiledStateGraph:
    """Create a run-scoped graph lazily for the LangGraph development server."""
    from research_assistant.graph import build_entry_graph

    del config
    return await asyncio.to_thread(build_entry_graph, "knowledge")
