"""Provide persistent SDK execution and cross-process task control."""

import asyncio
import inspect
import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AsyncExitStack
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    convert_to_messages,
    message_to_dict,
    messages_from_dict,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

from knowledge_agent.config import Settings
from knowledge_agent.graph import PrivateKnowledgeGraph
from research_assistant.diagnostics import failure_details
from research_assistant.execution import SESSION, RunSession
from research_assistant.ledger import ExecutionLedger
from research_assistant.policy import ExecutionLimits, ExecutionStopped, PriceCard

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver

logger = logging.getLogger(__name__)
_CLEANUP_TIMEOUT = 5.0


def _cleanup_error(primary: BaseException | None, error: BaseException) -> None:
    """Expose cleanup failure without replacing or leaking the original error."""
    reason = (
        error.reason if isinstance(error, ExecutionStopped) else type(error).__name__
    )
    logger.warning("execution_cleanup_failed reason=%s", reason)
    if primary is not None:
        primary.add_note(f"execution_cleanup_failed: {reason}")


async def _claim_session(ledger: ExecutionLedger, run_id: str) -> RunSession:
    """Drain an admitted claim if cancellation arrives before its thread returns."""
    claim = asyncio.create_task(asyncio.to_thread(RunSession, ledger, run_id))
    try:
        return await asyncio.shield(claim)
    except asyncio.CancelledError:
        session = await claim
        await session.close("interrupted")
        raise


class ExecutionControl:
    """Configure a graph without opening connections or touching cloud services."""

    def __init__(
        self,
        data_dir: Path,
        *,
        entry: str = "research_assistant",
        limits: ExecutionLimits | None = None,
        prices: PriceCard | None = None,
        model_name: str = "",
    ) -> None:
        """Keep the shared ledger path and immutable defaults for new tasks."""
        self.data_dir = data_dir
        self.entry = entry
        self.limits = limits
        self.prices = prices
        self.model_name = model_name
        self.configuration = ""
        self.models: list[object] = []
        self.producers: set[asyncio.Task[None]] = set()
        self._ledger: ExecutionLedger | None = None
        self._ledger_lock = Lock()

    def ledger(self) -> ExecutionLedger:
        """Open only short-lived SQLite connections, off the server event loop."""
        with self._ledger_lock:
            if self._ledger is None:
                self._ledger = ExecutionLedger(self.data_dir / "execution.sqlite")
            return self._ledger

    def prepare(self, payload: dict[str, object], thread_id: str) -> str:
        """Persist a fresh logical task before its first checkpoint or provider call."""
        data = dict(payload)
        data["messages"] = [
            message_to_dict(message)
            for message in convert_to_messages(data.get("messages", []))
        ]
        if self.entry != "research_assistant":
            data["source_mode"] = "web" if self.entry == "research" else "internal"
        data["_configuration"] = self.configuration
        return self.ledger().create(
            thread_id,
            self.entry,
            data,
            self.limits or ExecutionLimits.from_env(),
            self.prices or PriceCard.from_env(self.model_name, data_dir=self.data_dir),
        )

    async def close_models(self) -> None:
        """Close provider transports owned by a finished SDK runtime."""
        seen: set[int] = set()
        async with AsyncExitStack() as stack:
            if self._ledger is not None:
                stack.push_async_callback(asyncio.to_thread, self._ledger.close)
            for model in self.models:
                for name in ("root_client", "root_async_client"):
                    client = getattr(model, name, None)
                    if client is not None and id(client) not in seen:
                        seen.add(id(client))
                        stack.push_async_callback(self._close_client, client)

    @staticmethod
    async def _close_client(client: object) -> None:
        close = getattr(client, "close")
        async with asyncio.timeout(_CLEANUP_TIMEOUT):
            result = close()
            if inspect.isawaitable(result):
                await result


class ControlledResearchGraph(PrivateKnowledgeGraph):
    """Install controls at the graph boundary while retaining Agent Server copying."""

    def __init__(self, **kwargs: object) -> None:
        """Preserve control configuration when LangGraph installs its checkpointer."""
        control = kwargs.pop("_execution_control")
        if not isinstance(control, ExecutionControl):
            raise TypeError("invalid_execution_control")
        self._execution_control = control
        self._execution_tracing = bool(kwargs.pop("_execution_tracing", False))
        if self._execution_tracing:
            CompiledStateGraph.__init__(self, **kwargs)
        else:
            super().__init__(**kwargs)

    async def _produce(
        self,
        input: dict[str, object] | Command | None,
        config: RunnableConfig,
        queue: asyncio.Queue[object],
        kwargs: dict[str, object],
    ) -> None:
        control: ExecutionControl = self._execution_control
        async with AsyncExitStack() as stack:
            graph = self
            if self.checkpointer is None:
                from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

                await asyncio.to_thread(
                    control.data_dir.mkdir, parents=True, exist_ok=True
                )
                saver = await stack.enter_async_context(
                    AsyncSqliteSaver.from_conn_string(
                        str(control.data_dir / "checkpoints.sqlite")
                    )
                )
                graph = self.copy(update={"checkpointer": saver})
            ledger = await asyncio.to_thread(control.ledger)
            configurable = dict(config.get("configurable", {}))
            thread_id = str(configurable["thread_id"])
            run_id = configurable.pop("research_run_id", None)
            snapshot = None
            if input is None or isinstance(input, Command):
                snapshot = await graph.aget_state(config)
                saved_run_id = (
                    snapshot.values.get("run_id")
                    or (await asyncio.to_thread(ledger.latest, thread_id))["run_id"]
                )
                if run_id is not None and run_id != saved_run_id:
                    raise ExecutionStopped("checkpoint_task_mismatch")
                run_id = saved_run_id
                row = await asyncio.to_thread(ledger.get, str(run_id))
                if row["entry"] != control.entry:
                    raise ExecutionStopped("entry_mismatch")
                if not snapshot.values:
                    data = json.loads(str(row["input_json"]))
                    data["messages"] = messages_from_dict(data["messages"])
                    input = data
            elif run_id is None:
                run_id = await asyncio.to_thread(control.prepare, input, thread_id)
            row = await asyncio.to_thread(ledger.get, str(run_id))
            if row["thread_id"] != thread_id or row["entry"] != control.entry:
                raise ExecutionStopped("task_thread_mismatch")
            frozen_input = json.loads(str(row["input_json"]))
            if frozen_input.get("_configuration", "") != control.configuration:
                raise ExecutionStopped("runtime_configuration_changed")
            if (
                row["state"] == "completed"
                and row["result_json"]
                and (input is None or isinstance(input, Command))
            ):
                payload = json.loads(str(row["result_json"]))
                payload["messages"] = [
                    AIMessage(content=payload["answer"], id=f"research:{run_id}")
                ]
                payload["execution"] = await asyncio.to_thread(
                    ledger.status, str(run_id)
                )
                if snapshot is not None and snapshot.next:
                    await graph.aupdate_state(config, payload, as_node="render")
                method = (
                    CompiledStateGraph.astream
                    if self._execution_tracing
                    else PrivateKnowledgeGraph.astream
                )
                async for chunk in method(
                    graph, None, config, **{**kwargs, "durability": "sync"}
                ):
                    await queue.put(chunk)
                return
            if isinstance(input, dict) and control.entry != "research_assistant":
                input = {
                    **input,
                    "source_mode": "web" if control.entry == "research" else "internal",
                }
            session = await _claim_session(ledger, str(run_id))
            token = SESSION.set(session)
            runner = asyncio.current_task()
            if runner is None:
                raise ExecutionStopped("execution_task_required")
            monitor = asyncio.create_task(session.monitor(runner))
            state, reason = "interrupted", ""
            primary: BaseException | None = None
            try:
                if snapshot is not None:
                    from research_assistant.registry import EvidenceRegistry

                    # Verify frozen evidence before a resumed draft/model call.
                    await asyncio.to_thread(
                        EvidenceRegistry,
                        str(run_id),
                        control.data_dir / "research_runs" / str(run_id),
                    )
                method = (
                    CompiledStateGraph.astream
                    if self._execution_tracing
                    else PrivateKnowledgeGraph.astream
                )
                stream_options = {**kwargs, "durability": "sync"}
                async for chunk in method(graph, input, config, **stream_options):
                    await queue.put(chunk)
                snapshot = await graph.aget_state(config)
                state = "paused" if snapshot.next else "completed"
                if snapshot.values.get("status") == "error" and not snapshot.next:
                    state = "failed"
            except asyncio.CancelledError as error:
                primary = error
                if session.stop_reason == "timeout":
                    state, reason = "failed", "timeout"
                    primary = ExecutionStopped("timeout")
                    raise primary from None
                reason = session.stop_reason
                raise
            except BaseException as error:
                primary = error
                logger.warning(
                    "execution_failed run_id=%s detail=%s",
                    run_id,
                    failure_details(error),
                )
                state = "failed"
                reason = (
                    error.reason
                    if isinstance(error, ExecutionStopped)
                    else type(error).__name__
                )
                raise
            finally:
                monitor.cancel()
                await asyncio.gather(monitor, return_exceptions=True)
                checkpoint_id = None
                cleanup_failure: BaseException | None = None
                try:
                    snapshot = await graph.aget_state(config)
                    checkpoint_id = (
                        snapshot.config.get("configurable", {}).get("checkpoint_id", "")
                        if snapshot.config
                        else ""
                    )
                except BaseException as error:
                    cleanup_failure = error
                    _cleanup_error(primary, error)
                finally:
                    try:
                        await session.close(state, reason, checkpoint_id=checkpoint_id)
                    except BaseException as error:
                        _cleanup_error(primary or cleanup_failure, error)
                        cleanup_failure = cleanup_failure or error
                    finally:
                        SESSION.reset(token)
                if primary is None and cleanup_failure is not None:
                    raise cleanup_failure

    async def astream(
        self,
        input: dict[str, object] | Command | None,
        config: RunnableConfig | None = None,
        **kwargs: object,
    ) -> AsyncIterator[object]:
        """Own one producer task so cross-context stream consumers can cancel safely."""
        config = {**(config or {})}
        config["configurable"] = {**config.get("configurable", {})}
        config["configurable"].setdefault("thread_id", uuid4().hex)
        queue: asyncio.Queue[object] = asyncio.Queue(maxsize=32)
        producer = asyncio.create_task(self._produce(input, config, queue, kwargs))
        self._execution_control.producers.add(producer)
        producer.add_done_callback(self._execution_control.producers.discard)
        waiter = None
        try:
            while True:
                if producer.done() and queue.empty():
                    await producer
                    return
                waiter = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait(
                    [producer, waiter], return_when=asyncio.FIRST_COMPLETED
                )
                if waiter in done:
                    yield waiter.result()
                    waiter = None
                else:
                    waiter.cancel()
                    await asyncio.gather(waiter, return_exceptions=True)
                    waiter = None
        finally:
            if waiter is not None:
                waiter.cancel()
                await asyncio.gather(waiter, return_exceptions=True)
            if not producer.done():
                producer.cancel()
            try:
                await asyncio.wait_for(
                    asyncio.shield(producer), timeout=_CLEANUP_TIMEOUT
                )
            except (asyncio.CancelledError, TimeoutError):
                pass

    def invoke(
        self,
        input: dict[str, object] | Command | None,
        config: RunnableConfig | None = None,
        **kwargs: object,
    ) -> dict[str, object]:
        """Run the guarded async implementation from synchronous SDK code."""
        return asyncio.run(self.ainvoke(input, config, **kwargs))

    def stream(
        self,
        input: dict[str, object] | Command | None,
        config: RunnableConfig | None = None,
        **kwargs: object,
    ) -> Iterator[object]:
        """Provide a synchronous bounded facade; async streaming is recommended."""

        async def collect() -> list[object]:
            return [chunk async for chunk in self.astream(input, config, **kwargs)]

        yield from asyncio.run(collect())


def controlled_graph(
    graph: CompiledStateGraph, control: ExecutionControl, *, tracing: bool
) -> CompiledStateGraph:
    """Wrap a compiled graph without interfering with host checkpointer injection."""
    attributes = {
        key: value for key, value in vars(graph).items() if key != "__orig_class__"
    }
    return ControlledResearchGraph(
        **attributes, _execution_control=control, _execution_tracing=tracing
    )


@dataclass(frozen=True)
class TaskHandle:
    """Identify one logical task independently of its server execution attempts."""

    run_id: str
    thread_id: str


class ResearchRuntime:
    """Own an SDK checkpointer, task producers and provider client lifetimes."""

    def __init__(
        self,
        settings: Settings,
        *,
        limits: ExecutionLimits | None = None,
        prices: PriceCard | None = None,
        graph_factory: Callable[..., CompiledStateGraph] | None = None,
    ) -> None:
        """Allow network-free graph injection for crash and control acceptance tests."""
        self.settings, self.limits = settings, limits
        self.prices = prices
        self.graph_factory = graph_factory
        self._stack = AsyncExitStack()
        self._graphs: dict[str, CompiledStateGraph] = {}
        self._controls: dict[str, ExecutionControl] = {}
        self._tasks: dict[str, asyncio.Task[dict[str, object]]] = {}
        self._saver: BaseCheckpointSaver | None = None
        self._factory_lock = asyncio.Lock()

    async def __aenter__(self) -> "ResearchRuntime":
        """Open the official asynchronous SQLite checkpointer exactly once."""
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        await asyncio.to_thread(
            self.settings.data_dir.mkdir, parents=True, exist_ok=True
        )
        try:
            saver = await self._stack.enter_async_context(
                AsyncSqliteSaver.from_conn_string(
                    str(self.settings.data_dir / "checkpoints.sqlite")
                )
            )
            # Bootstrap schema before several entry graphs share this connection.
            await saver.aget_tuple(
                {"configurable": {"thread_id": "__runtime_bootstrap__"}}
            )
            self._saver = saver
        except BaseException:
            await self._stack.aclose()
            raise
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Drain producers and retain interrupted tasks for a later process."""
        primary = exc[1] if len(exc) > 1 and isinstance(exc[1], BaseException) else None
        failure: BaseException | None = None
        try:
            for task in self._tasks.values():
                if not task.done():
                    task.cancel()
            async with asyncio.timeout(_CLEANUP_TIMEOUT):
                await asyncio.gather(*self._tasks.values(), return_exceptions=True)
                producers = [p for c in self._controls.values() for p in c.producers]
                await asyncio.gather(*producers, return_exceptions=True)
        except BaseException as error:
            failure = error
            _cleanup_error(primary, error)
        finally:
            try:
                await self._stack.aclose()
            except BaseException as error:
                _cleanup_error(primary or failure, error)
                failure = failure or error
            finally:
                self._saver = None
                self._graphs.clear()
                self._controls.clear()
                self._tasks.clear()
        if primary is None and failure is not None:
            raise failure

    async def _graph(self, entry: str) -> CompiledStateGraph:
        if entry not in {"research_assistant", "research", "knowledge"}:
            raise ExecutionStopped("unknown_entry")
        if self._saver is None:
            raise ExecutionStopped("runtime_context_required")
        async with self._factory_lock:
            if entry not in self._graphs:
                from research_assistant.graph import build_default_graph

                control = ExecutionControl(
                    self.settings.data_dir,
                    entry=entry,
                    limits=self.limits,
                    prices=self.prices,
                    model_name=self.settings.deepseek_model,
                )
                self._controls[entry] = control
                self._stack.push_async_callback(control.close_models)
                factory = self.graph_factory or build_default_graph
                self._graphs[entry] = await asyncio.to_thread(
                    factory, self.settings, control=control, checkpointer=self._saver
                )
        return self._graphs[entry]

    async def start(
        self,
        payload: dict[str, object],
        *,
        entry: str = "research_assistant",
        thread_id: str | None = None,
    ) -> TaskHandle:
        """Submit work and return its ID before any external request begins."""
        graph = await self._graph(entry)
        thread_id = thread_id or uuid4().hex
        run_id = await asyncio.to_thread(
            self._controls[entry].prepare, payload, thread_id
        )
        config = {"configurable": {"thread_id": thread_id, "research_run_id": run_id}}
        self._tasks[run_id] = asyncio.create_task(graph.ainvoke(payload, config))
        return TaskHandle(run_id, thread_id)

    async def resume(
        self, run_id: str, *, resume_value: object | None = None
    ) -> TaskHandle:
        """Resume the latest checkpoint without accepting replacement limits or input."""
        ledger = await asyncio.to_thread(
            ExecutionControl(self.settings.data_dir).ledger
        )
        row = await asyncio.to_thread(ledger.get, run_id)
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            raise ExecutionStopped("task_already_running")
        if row["state"] in {"cancelled", "failed"}:
            raise ExecutionStopped(f"task_{row['state']}")
        if (
            row["owner"]
            and ledger._alive(int(str(row["pid"])))
            and float(str(row["lease_until"])) > time.time()
        ):
            raise ExecutionStopped("task_already_running")
        graph = await self._graph(str(row["entry"]))
        config = {
            "configurable": {"thread_id": row["thread_id"], "research_run_id": run_id}
        }
        value = Command(resume=resume_value) if resume_value is not None else None
        self._tasks[run_id] = asyncio.create_task(graph.ainvoke(value, config))
        return TaskHandle(run_id, str(row["thread_id"]))

    async def wait(self, run_id: str) -> dict[str, object]:
        """Wait for a task submitted by this runtime."""
        return await self._tasks[run_id]

    async def status(self, run_id: str) -> dict[str, object]:
        """Query progress independently of the running graph's process."""
        ledger = await asyncio.to_thread(
            ExecutionControl(self.settings.data_dir).ledger
        )
        return await asyncio.to_thread(ledger.status, run_id)

    async def result(self, run_id: str) -> dict[str, object] | None:
        """Read a committed result even if the process died before its last checkpoint."""
        ledger = await asyncio.to_thread(
            ExecutionControl(self.settings.data_dir).ledger
        )
        row = await asyncio.to_thread(ledger.get, run_id)
        return json.loads(str(row["result_json"])) if row["result_json"] else None

    async def pause(self, run_id: str) -> dict[str, object]:
        """Request resumable cancellation of in-flight work."""
        return await self._request(run_id, "pause")

    async def cancel(self, run_id: str) -> dict[str, object]:
        """Terminate a logical task permanently."""
        return await self._request(run_id, "cancel")

    async def _request(self, run_id: str, action: str) -> dict[str, object]:
        ledger = await asyncio.to_thread(
            ExecutionControl(self.settings.data_dir).ledger
        )
        await asyncio.to_thread(ledger.request, run_id, action)
        task = self._tasks.get(run_id)
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait_for(
                asyncio.gather(task, return_exceptions=True), timeout=5
            )
        elif task is None:
            async with asyncio.timeout(5):
                while True:
                    row = await asyncio.to_thread(ledger.get, run_id)
                    if not row["owner"] or not ledger._alive(int(str(row["pid"]))):
                        break
                    await asyncio.sleep(0.05)
        return await asyncio.to_thread(ledger.status, run_id)
