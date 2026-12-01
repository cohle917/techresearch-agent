"""Enforce durable resource reservations underneath agents and model helpers."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal, TypeVar
from uuid import uuid4

import httpx
from langchain_core.callbacks import (
    AsyncCallbackManagerForLLMRun,
    CallbackManagerForLLMRun,
)
from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphBubbleUp

from research_assistant.diagnostics import failure_details
from research_assistant.ledger import ExecutionLedger
from research_assistant.policy import (
    ExecutionLimits,
    ExecutionStopped,
    PriceCard,
    fingerprint,
)

T = TypeVar("T")
logger = logging.getLogger(__name__)
SESSION: ContextVar["RunSession | None"] = ContextVar("research_session", default=None)
PHASE: ContextVar[str] = ContextVar("research_phase", default="plan")
AGENT: ContextVar[str] = ContextVar("research_agent_scope", default="coordinator")
OPERATION: ContextVar[str] = ContextVar("research_operation_scope", default="")


def current_session() -> "RunSession | None":
    """Obtain accounting context independently of tracing callbacks."""
    return SESSION.get()


def require_session() -> "RunSession":
    """Fail closed when a controlled node loses its accounting context."""
    session = current_session()
    if session is None:
        raise ExecutionStopped("execution_context_required")
    return session


def transient(error: Exception, *, depth: int = 0) -> bool:
    """Retry only transport failures and transient HTTP responses."""
    if isinstance(error, (TimeoutError, httpx.TransportError)):
        return True
    if isinstance(getattr(error, "source", None), httpx.TransportError):
        return True
    status = getattr(error, "status_code", None)
    response = getattr(error, "response", None)
    status = status or getattr(response, "status_code", None)
    if status == 429 or (isinstance(status, int) and 500 <= status < 600):
        return True
    # OpenAI wraps httpx transport exceptions rather than exposing their type.
    from openai import APIConnectionError, APITimeoutError

    if isinstance(error, (APIConnectionError, APITimeoutError)):
        return True
    # Collectors deliberately replace provider messages with safe public text.
    # Classify their explicit cause without losing 429/5xx/transport semantics.
    cause = error.__cause__
    return (
        isinstance(cause, Exception)
        and cause is not error
        and depth < 3
        and transient(cause, depth=depth + 1)
    )


class RunSession:
    """Hold cancellable resources for one fenced attempt, never checkpoint them."""

    def __init__(self, ledger: ExecutionLedger, run_id: str) -> None:
        """Reload the original limits and price card on every resumed attempt."""
        self.ledger, self.run_id = ledger, run_id
        row = ledger.get(run_id)
        self.limits = ExecutionLimits.model_validate_json(str(row["limits_json"]))
        self.prices = PriceCard.model_validate_json(str(row["prices_json"]))
        self.owner = uuid4().hex
        self.epoch = ledger.claim(run_id, self.owner)
        try:
            self._base_active = float(str(ledger.get(run_id)["active_seconds"]))
        except BaseException:
            ledger.finish(
                run_id, self.epoch, "interrupted", "session_initialization_failed"
            )
            raise
        self.started = self._last_tick = time.monotonic()
        self.pool = asyncio.Semaphore(self.limits.max_concurrency)
        self.locks: dict[str, asyncio.Lock] = {}
        self.stop_reason = ""

    def remaining(self) -> float:
        """Exclude time spent paused or between processes from active time."""
        return max(
            0,
            self.limits.active_seconds
            - self._base_active
            - (time.monotonic() - self.started),
        )

    def check(self) -> None:
        """Fence local writes and reject late work after a control request."""
        with self.ledger._connect() as connection:
            self.ledger.check(connection, self.run_id, self.epoch)
        if self.remaining() <= 0:
            raise ExecutionStopped("timeout")

    @contextmanager
    def phase(self, name: str, operation_id: str = "") -> Iterator[None]:
        """Keep the current accounting phase scoped to the actual async task."""
        token = PHASE.set(name)
        operation = OPERATION.set(operation_id)
        try:
            yield
        finally:
            PHASE.reset(token)
            OPERATION.reset(operation)

    async def monitor(self, runner: asyncio.Task[None]) -> None:
        """Observe cross-process cancel/pause requests without blocking network cleanup."""
        while True:
            await asyncio.sleep(0.2)
            now = time.monotonic()
            try:
                if self._last_tick == self.started or now - self._last_tick >= 1:
                    # Shield and drain an admitted write before final accounting;
                    # cancelling to_thread does not stop its underlying writer.
                    write = asyncio.create_task(
                        asyncio.to_thread(
                            self.ledger.heartbeat,
                            self.run_id,
                            self.epoch,
                            now - self._last_tick,
                        )
                    )
                    try:
                        state = await asyncio.shield(write)
                    finally:
                        await write
                        self._last_tick = now
                else:
                    row = await asyncio.to_thread(self.ledger.get, self.run_id)
                    state = (
                        str(row["state"])
                        if row["epoch"] == self.epoch
                        else "stale_execution"
                    )
                if state == "running" and self.remaining() <= 0:
                    state = "timeout"
            except Exception:
                # A lost watchdog must stop dispatch, never leave an unchecked graph.
                self.stop_reason = "execution_ledger_unavailable"
                runner.cancel()
                return
            if state in {"completed", "failed"}:
                return
            if state != "running":
                self.stop_reason = state
                runner.cancel()
                return

    async def close(
        self, state: str, reason: str = "", *, checkpoint_id: str | None = None
    ) -> None:
        """Flush active time and relinquish the execution lease."""
        now = time.monotonic()
        await asyncio.to_thread(
            self.ledger.finish,
            self.run_id,
            self.epoch,
            state,
            reason,
            elapsed=now - self._last_tick,
            checkpoint_id=checkpoint_id,
        )

    async def _reserve(self, key: str, kind: str, tokens: int, cost: int) -> int:
        await asyncio.to_thread(self.check)
        try:
            return await asyncio.to_thread(
                self.ledger.reserve,
                self.run_id,
                self.epoch,
                key,
                kind,
                AGENT.get() if kind == "model" and PHASE.get() == "collect" else "",
                tokens,
                cost,
                research=PHASE.get() in {"plan", "collect"},
            )
        except ExecutionStopped as error:
            await self.note(error.reason)
            raise

    async def note(self, reason: str) -> None:
        """Keep the reason in durable metadata even if a caller handles the error."""
        await asyncio.to_thread(self.ledger.note, self.run_id, self.epoch, reason)

    async def tool(
        self,
        kind: str,
        identity: object,
        action: Callable[[], Awaitable[T]],
        *,
        encode: Callable[[T], object] | None = None,
        decode: Callable[[object], T] | None = None,
    ) -> T:
        """Prepay every attempt, bound retries, and persist provider circuit failures."""
        key = f"tool:{kind}:{fingerprint(identity)}"
        async with self.locks.setdefault(key, asyncio.Lock()):
            if decode is not None:
                cached = await asyncio.to_thread(self.ledger.cached, self.run_id, key)
                if cached is not None:
                    await asyncio.to_thread(self.check)
                    return decode(cached)
            failures = await asyncio.to_thread(
                self.ledger.records, self.run_id, "failures"
            )
            if int(str(failures.get(kind, 0))) >= 3:
                raise ExecutionStopped("tool_circuit_open")
            try:
                cost = self.prices.tool_cost(kind)
            except ExecutionStopped as error:
                await self.note(error.reason)
                raise
            for retry in range(2):
                attempt = await self._reserve(key, kind, 0, cost)
                try:
                    async with asyncio.timeout(
                        min(self.limits.tool_timeout, self.remaining())
                    ):
                        result = await action()
                    await asyncio.to_thread(self.check)
                    await asyncio.to_thread(
                        self.ledger.settle,
                        self.run_id,
                        self.epoch,
                        key,
                        attempt,
                        result=encode(result) if encode else None,
                    )
                    await asyncio.to_thread(
                        self.ledger.put, self.run_id, self.epoch, "failures", kind, 0
                    )
                    return result
                except (asyncio.CancelledError, GraphBubbleUp):
                    raise
                except Exception as error:
                    logger.warning(
                        "execution_tool_failed kind=%s detail=%s",
                        kind,
                        failure_details(error),
                    )
                    # Failed/unknown paid calls retain their full reservation.
                    count = await asyncio.to_thread(
                        self.ledger.failure, self.run_id, self.epoch, kind
                    )
                    if (
                        count >= 3
                        or retry
                        or not transient(error)
                        or self.remaining() <= 0.5
                    ):
                        raise
                    await asyncio.sleep(min(0.5, self.remaining()))
        raise ExecutionStopped("retry_limit")

    async def model(
        self,
        payload: dict[str, object],
        message_count: int,
        action: Callable[[], Awaitable[ChatResult]],
        output_limit: int,
    ) -> ChatResult:
        """Account at the model boundary, including Deep Agents summarization."""
        key = f"model:{PHASE.get()}:{OPERATION.get()}:{AGENT.get()}:{fingerprint(payload)}"
        async with self.locks.setdefault(key, asyncio.Lock()):
            cached = await asyncio.to_thread(self.ledger.cached, self.run_id, key)
            if isinstance(cached, dict):
                await asyncio.to_thread(self.check)
                return ChatResult(
                    generations=[
                        ChatGeneration(message=messages_from_dict([cached])[0])
                    ]
                )
            if payload.get("model") != self.prices.model:
                raise ExecutionStopped("price_model_mismatch")
            input_tokens = await asyncio.to_thread(
                self.prices.input_bound, payload, message_count
            )
            cost = self.prices.model_cost(input_tokens, output_limit)
            for retry in range(2):
                attempt = await self._reserve(
                    key, "model", input_tokens + output_limit, cost
                )
                try:
                    async with asyncio.timeout(
                        min(self.limits.model_timeout, self.remaining())
                    ):
                        result = await action()
                    message = result.generations[0].message
                    usage = getattr(message, "usage_metadata", None)
                    tokens, actual = None, None
                    if usage:
                        if any(
                            type(usage.get(key)) is not int or usage[key] < 0
                            for key in ("input_tokens", "output_tokens")
                        ):
                            raise ExecutionStopped("invalid_usage_metadata")
                        tokens = int(usage["input_tokens"]) + int(
                            usage["output_tokens"]
                        )
                        actual = self.prices.model_cost(
                            usage["input_tokens"], usage["output_tokens"]
                        )
                    await asyncio.to_thread(
                        self.ledger.settle,
                        self.run_id,
                        self.epoch,
                        key,
                        attempt,
                        tokens=tokens,
                        cost=actual,
                        result=message_to_dict(message),
                    )
                    return result
                except ExecutionStopped as error:
                    await self.note(error.reason)
                    raise
                except (asyncio.CancelledError, GraphBubbleUp):
                    raise
                except Exception as error:
                    logger.warning(
                        "execution_model_failed phase=%s detail=%s",
                        PHASE.get(),
                        failure_details(error),
                    )
                    if retry or not transient(error) or self.remaining() <= 0.5:
                        raise
                    await asyncio.sleep(min(0.5, self.remaining()))
        raise ExecutionStopped("retry_limit")


class BudgetedChatOpenAI(ChatOpenAI):
    """Keep provider calls under one guard even when middleware calls the model."""

    disable_streaming: bool | Literal["tool_calling"] = True
    streaming: bool = False
    max_retries: int | None = 0
    n: int | None = 1

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        session = current_session()
        if session is None:
            raise ExecutionStopped("execution_context_required")
        if self.max_retries != 0 or self.streaming:
            raise ExecutionStopped("uncontrolled_model_transport")
        if any(not isinstance(message.content, str) for message in messages):
            raise ExecutionStopped("unsupported_billing_content")
        limits = [session.limits.max_output_tokens]
        requested = [
            self.max_tokens,
            kwargs.pop("max_tokens", None),
            kwargs.pop("max_completion_tokens", None),
        ]
        for value in requested:
            if value is not None:
                if type(value) is not int or value <= 0:
                    raise ExecutionStopped("invalid_output_limit")
                limits.append(value)
        limit = min(limits)
        kwargs["max_tokens"] = limit
        payload = self._get_request_payload(messages, stop=stop, **kwargs)
        tools = payload.get("tools") or []
        extra = payload.get("extra_body") or {}
        if (
            payload.get("n", 1) != 1
            or payload.get("max_completion_tokens", payload.get("max_tokens")) != limit
            or "max_output_tokens" in payload
            or self._use_responses_api(payload)
            or any(
                not isinstance(item, dict) or item.get("type") != "function"
                for item in tools
            )
            or not isinstance(extra, dict)
            or {
                "model",
                "n",
                "stream",
                "max_tokens",
                "max_completion_tokens",
                "max_output_tokens",
                "tools",
            }.intersection(extra)
        ):
            raise ExecutionStopped("unsupported_billing_request")

        async def call() -> ChatResult:
            return await super(BudgetedChatOpenAI, self)._agenerate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )

        try:
            return await session.model(payload, len(messages), call, limit)
        except ExecutionStopped as error:
            await session.note(error.reason)
            raise

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> AsyncIterator[ChatGenerationChunk]:
        # Public astream() falls back to the guarded ainvoke() by default.
        # Never allow a transport override to bypass whole-call reservations.
        raise ExecutionStopped("streaming_transport_disabled")
        yield  # pragma: no cover

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: object,
    ) -> ChatResult:
        # The graph's synchronous facade runs its async implementation. A hidden
        # sync provider call must not bypass accounting or resist cancellation.
        raise ExecutionStopped("async_model_required")
