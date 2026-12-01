import asyncio
from threading import Event
from types import SimpleNamespace

import pytest
from langgraph.graph import END, START, StateGraph
from runtime_worker import Scenario, prices
from test_execution_runtime import new_session
from test_ledger_process import create_task, finish, launch, stop
from typing_extensions import TypedDict

from knowledge_agent.config import Settings
from research_assistant.ledger import ExecutionLedger
from research_assistant.policy import ExecutionStopped
from research_assistant.runtime import ResearchRuntime, controlled_graph


@pytest.mark.parametrize("other_process", [False, True])
async def test_concurrent_sdk_entries_finish_and_release_owners(
    tmp_path, other_process
):
    scenario = Scenario(tmp_path)
    scenario.delay = 0.3
    ledger, budget_run, epoch = create_task(tmp_path)
    worker = None
    if other_process:
        worker = await launch(
            ledger.path,
            "reserve",
            "--run-id",
            budget_run,
            "--epoch",
            str(epoch),
            "--worker",
            "competing-sdk",
        )
    try:
        await _concurrent_entries(tmp_path, scenario)
        if worker is not None:
            assert (await finish(worker))["results"] == [1] * 20
            assert ledger.status(budget_run)["tokens"] == 20
    finally:
        if worker is not None:
            await stop(worker)
        ledger.finish(budget_run, epoch, "completed")
        ledger.close()


async def _concurrent_entries(tmp_path, scenario):
    async with ResearchRuntime(
        Settings(data_dir=tmp_path),
        prices=prices(tmp_path),
        graph_factory=scenario.graph,
    ) as runtime:

        async def execute(entry):
            handle = await runtime.start(
                {
                    "messages": [{"role": "user", "content": "目标恢复时间是多少？"}],
                    "source_mode": "web" if entry == "research" else "internal",
                    "execution_mode": "direct",
                },
                entry=entry,
            )
            result = await runtime.wait(handle.run_id)
            assert result["status"] == "answered"
            assert result["citations"]
            return handle.run_id

        runs = await asyncio.wait_for(
            asyncio.gather(
                *(
                    execute(entry)
                    for entry in ("knowledge", "research", "research_assistant")
                )
            ),
            60,
        )
    ledger = ExecutionLedger(tmp_path / "execution.sqlite")
    for run_id in runs:
        row = ledger.get(run_id)
        assert row["state"] == "completed"
        assert row["owner"] == "" and row["pid"] == 0
        assert row["checkpoint_id"]


def test_wal_survives_short_transactions_and_reopens_without_lost_charges(tmp_path):
    ledger, run_id, epoch = create_task(tmp_path)
    wal = tmp_path / "execution.sqlite-wal"
    original = wal.stat().st_ino
    ledger.reserve(run_id, epoch, "first", "model", "", 1, 1, research=False)
    assert ledger.status(run_id)["tokens"] == 1
    assert wal.stat().st_ino == original
    ledger.close()
    reopened = ExecutionLedger(ledger.path)
    assert reopened.status(run_id)["tokens"] == 1
    reopened.close()


def test_diagnostics_retain_causes_and_locations_without_exception_text():
    import json

    from research_assistant.diagnostics import failure_details

    try:
        try:
            raise ValueError("api_key=private-question-body")
        except ValueError as cause:
            raise ExecutionStopped("ledger_busy") from cause
    except ExecutionStopped as error:
        details = failure_details(error)
    assert details["reason"] == "ledger_busy"
    assert details["cause"]["type"] == "ValueError"
    assert details["frames"]
    assert "private-question-body" not in json.dumps(details)


async def test_finalization_does_not_depend_on_heartbeat_write(tmp_path, monkeypatch):
    session = new_session(tmp_path)

    def unavailable(*args):
        raise ExecutionStopped("ledger_busy")

    monkeypatch.setattr(session.ledger, "heartbeat", unavailable)
    await session.close("interrupted")
    row = session.ledger.get(session.run_id)
    assert row["state"] == "interrupted"
    assert row["owner"] == "" and row["pid"] == 0
    assert row["active_seconds"] > 0


async def test_checkpoint_cleanup_failure_releases_owner_preserves_original(
    tmp_path, monkeypatch
):
    class State(TypedDict):
        value: str

    original = ValueError("provider-private-message")

    def factory(settings, control, checkpointer):
        async def fail(state):
            raise original

        graph = StateGraph(State)
        graph.add_node("fail", fail)
        graph.add_edge(START, "fail")
        graph.add_edge("fail", END)
        return controlled_graph(
            graph.compile(checkpointer=checkpointer), control, tracing=False
        )

    async with ResearchRuntime(
        Settings(data_dir=tmp_path), graph_factory=factory
    ) as runtime:
        graph = await runtime._graph("knowledge")

        async def broken_checkpoint(*args, **kwargs):
            raise RuntimeError("checkpoint-private-message")

        monkeypatch.setattr(graph, "aget_state", broken_checkpoint)
        handle = await runtime.start({"value": "test"}, entry="knowledge")
        with pytest.raises(ValueError) as caught:
            await runtime.wait(handle.run_id)
        assert caught.value is original
        assert "execution_cleanup_failed: RuntimeError" in original.__notes__
        status = await runtime.status(handle.run_id)
        assert status["state"] == "failed" and status["reason"] == "ValueError"
    row = ExecutionLedger(tmp_path / "execution.sqlite").get(handle.run_id)
    assert row["owner"] == "" and row["pid"] == 0


@pytest.mark.parametrize("body_error", [False, True])
async def test_exit_timeout_closes_all_clients_and_checkpoint(
    tmp_path, monkeypatch, body_error
):
    import research_assistant.runtime as module

    closed = []

    class SyncClient:
        def close(self):
            closed.append("sync")

    class AsyncClient:
        async def close(self):
            closed.append("async")
            raise RuntimeError("close-private-message")

    scenario = Scenario(tmp_path)
    runtime = ResearchRuntime(Settings(data_dir=tmp_path), graph_factory=scenario.graph)
    await runtime.__aenter__()
    saver = runtime._saver
    await runtime._graph("knowledge")
    runtime._controls["knowledge"].models.append(
        SimpleNamespace(
            root_client=SyncClient(),
            root_async_client=AsyncClient(),
        )
    )
    entered = asyncio.Event()

    async def slow_cancel():
        try:
            entered.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(1)

    runtime._tasks["fixture"] = asyncio.create_task(slow_cancel())
    await entered.wait()
    monkeypatch.setattr(module, "_CLEANUP_TIMEOUT", 0.05)
    original = ValueError("original-private-message") if body_error else None
    if body_error:
        await runtime.__aexit__(ValueError, original, None)
        assert "execution_cleanup_failed: TimeoutError" in original.__notes__
    else:
        with pytest.raises(TimeoutError):
            await runtime.__aexit__(None, None, None)
    assert set(closed) == {"sync", "async"}
    assert runtime._saver is None
    with pytest.raises(ValueError, match="no active connection"):
        await saver.conn.execute("SELECT 1")


async def test_cancel_during_claim_does_not_leave_running_owner(tmp_path, monkeypatch):
    original = ExecutionLedger.claim
    entered, release = Event(), Event()

    def claim(ledger, *args):
        epoch = original(ledger, *args)
        entered.set()
        assert release.wait(3)
        return epoch

    monkeypatch.setattr(ExecutionLedger, "claim", claim)
    scenario = Scenario(tmp_path)
    async with ResearchRuntime(
        Settings(data_dir=tmp_path), graph_factory=scenario.graph
    ) as runtime:
        handle = await runtime.start(
            {"messages": [{"role": "user", "content": "RTO?"}]}
        )
        assert await asyncio.to_thread(entered.wait, 2)
        runtime._tasks[handle.run_id].cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await runtime.wait(handle.run_id)
        row = ExecutionLedger(tmp_path / "execution.sqlite").get(handle.run_id)
        assert row["state"] == "interrupted"
        assert row["owner"] == "" and row["pid"] == 0
