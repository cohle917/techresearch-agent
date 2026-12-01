import asyncio
import hashlib
import json
from decimal import Decimal

import httpx
import pytest
from langchain_core.messages import HumanMessage
from runtime_worker import NativeModel, Scenario, prices
from test_unified_graph import input_for
from test_unified_graph import setup as setup

from knowledge_agent.config import Settings
from research_assistant.execution import SESSION, BudgetedChatOpenAI, RunSession
from research_assistant.graph import build_graph
from research_assistant.ledger import ExecutionLedger
from research_assistant.policy import ExecutionLimits, ExecutionStopped, PriceCard
from research_assistant.runtime import ExecutionControl, ResearchRuntime


def price_card(tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = tmp_path / "fake-model-tokenizer.json"
    tokenizer.save(str(path))
    return PriceCard(
        version="test-only",
        model="fake-chat",
        input_cny_per_million=Decimal("1"),
        output_cny_per_million=Decimal("2"),
        tavily_cny_per_search=Decimal("0.1"),
        qdrant_cny_per_query=Decimal("0.01"),
        tokenizer_path=str(path),
        tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def new_session(tmp_path, *, limits=None, prices=None):
    ledger = ExecutionLedger(tmp_path / "execution.sqlite")
    run_id = ledger.create(
        "thread",
        "research_assistant",
        {},
        limits or ExecutionLimits(),
        prices or price_card(tmp_path),
    )
    return RunSession(ledger, run_id)


async def test_atomic_shared_money_and_token_reservations_survive_reopen(tmp_path):
    session = new_session(
        tmp_path, limits=ExecutionLimits(max_cost_cny=Decimal("1"), max_tokens=100)
    )

    async def reserve(index):
        try:
            return await asyncio.to_thread(
                session.ledger.reserve,
                session.run_id,
                session.epoch,
                str(index),
                "model",
                "",
                60,
                600_000,
                research=False,
            )
        except ExecutionStopped as error:
            return error.reason

    results = await asyncio.gather(reserve(1), reserve(2), reserve(3))
    assert results.count(1) == 1
    assert results.count("token_limit") == 2
    await session.close("interrupted")
    reopened = ExecutionLedger(tmp_path / "execution.sqlite")
    resumed = RunSession(reopened, session.run_id)
    status = reopened.status(session.run_id)
    assert status["cost_micros_cny"] == 600_000
    assert status["tokens"] == 60
    assert status["remaining_tokens"] == 40
    await resumed.close("interrupted")


async def test_model_boundary_caps_output_accounts_usage_and_replays_without_http(
    tmp_path,
):
    session = new_session(tmp_path)
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "fake-response",
                "object": "chat.completion",
                "created": 1,
                "model": "fake-chat",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = BudgetedChatOpenAI(
            model="fake-chat",
            api_key="test",
            base_url="https://fake.invalid/v1",
            http_async_client=client,
            max_retries=0,
            disable_streaming=True,
        )
        token = SESSION.set(session)
        try:
            await model.ainvoke(
                [HumanMessage(content="test")], max_completion_tokens=999999
            )
            await model.ainvoke([HumanMessage(content="test")])
        finally:
            SESSION.reset(token)
            await session.close("interrupted")
        assert len(requests) == 1
        assert (
            requests[0].get("max_completion_tokens", requests[0].get("max_tokens"))
            == 4096
        )
        status = session.ledger.status(session.run_id)
        assert status["tokens"] == 12 and status["cost_micros_cny"] == 14
        resumed = RunSession(session.ledger, session.run_id)
        token = SESSION.set(resumed)
        try:
            assert (await model.ainvoke([HumanMessage(content="test")])).text == "done"
            assert len(requests) == 1
        finally:
            SESSION.reset(token)
            await resumed.close("completed")


async def test_missing_prices_or_tokenizer_never_sends_request(tmp_path):
    session = new_session(tmp_path, prices=PriceCard(model="fake-chat"))
    calls = []

    async def action():
        calls.append(1)

    token = SESSION.set(session)
    try:
        with pytest.raises(ExecutionStopped, match="model_tokenizer_unavailable"):
            await session.model({"model": "fake-chat", "messages": []}, 0, action, 10)
        with pytest.raises(ExecutionStopped, match="tool_price_unavailable"):
            await session.tool("tavily", "query", action)
        assert not calls
    finally:
        SESSION.reset(token)
        await session.close("failed")


async def test_tool_timeouts_retry_once_then_persist_circuit_breaker(tmp_path):
    session = new_session(tmp_path, limits=ExecutionLimits(tool_timeout=0.01))
    calls = []

    async def hang():
        calls.append(1)
        await asyncio.Event().wait()

    token = SESSION.set(session)
    try:
        with pytest.raises(TimeoutError):
            await session.tool("tavily", "first", hang)
        assert len(calls) == 2
        with pytest.raises(TimeoutError):
            await session.tool("tavily", "second", hang)
        with pytest.raises(ExecutionStopped, match="tool_circuit_open"):
            await session.tool("tavily", "third", hang)
        assert len(calls) <= 4
    finally:
        SESSION.reset(token)
        await session.close("interrupted")
    resumed = RunSession(session.ledger, session.run_id)
    with pytest.raises(ExecutionStopped, match="tool_circuit_open"):
        await resumed.tool("tavily", "fourth", hang)
    await resumed.close("failed")


async def test_direct_runtime_publishes_with_persistent_checkpoint_and_legacy_metadata(
    setup,
):
    directory, _, _, internal, web, planner, writer, verifier = setup

    def factory(settings, **kwargs):
        return build_graph(
            internal, web, planner, writer, verifier, data_dir=directory, **kwargs
        )

    settings = Settings(data_dir=directory)
    async with ResearchRuntime(settings, graph_factory=factory) as runtime:
        handle = await runtime.start(input_for())
        result = await runtime.wait(handle.run_id)
        assert result["status"] == "answered"
        assert result["execution"]["strategy"] == "direct"
        status = await runtime.status(handle.run_id)
        assert status["state"] == "completed" and status["checkpoint_id"]
        assert result["run_id"] == handle.run_id
        assert (directory / "checkpoints.sqlite").is_file()
        legacy = await runtime.start(input_for("web"), entry="knowledge")
        result = await runtime.wait(legacy.run_id)
        assert result["status"] == "answered"
        assert result["citations"][0]["document_id"] == "doc"
        assert "evidence" not in result["citations"][0]


async def test_cancel_network_wait_is_terminal_and_fences_late_writes(setup):
    directory, snapshot, _, _, web, planner, writer, verifier = setup
    entered = asyncio.Event()
    closed = asyncio.Event()

    class Blocking:
        async def collect(self, task, registry):
            entered.set()
            await asyncio.Event().wait()

        async def aclose(self):
            closed.set()

    def factory(settings, **kwargs):
        return build_graph(
            Blocking, web, planner, writer, verifier, data_dir=directory, **kwargs
        )

    async with ResearchRuntime(
        Settings(data_dir=directory), graph_factory=factory
    ) as runtime:
        handle = await runtime.start(input_for())
        await asyncio.wait_for(entered.wait(), timeout=3)
        status = await asyncio.wait_for(runtime.cancel(handle.run_id), timeout=2)
        assert closed.is_set() and status["state"] == "cancelled"
        assert not (directory / "research_runs" / handle.run_id / "report.md").exists()
        with pytest.raises(ExecutionStopped, match="task_cancelled"):
            await runtime.resume(handle.run_id)
        ledger = ExecutionControl(directory).ledger()
        row = ledger.get(handle.run_id)
        with pytest.raises(ExecutionStopped):
            ledger.put(handle.run_id, row["epoch"], "evidence", "late", {})


async def test_same_task_cannot_have_two_active_execution_owners(tmp_path):
    session = new_session(tmp_path)
    with pytest.raises(ExecutionStopped, match="task_already_running"):
        RunSession(session.ledger, session.run_id)
    await session.close("interrupted")


async def test_research_budget_preserves_finalization_allowance(tmp_path):
    session = new_session(
        tmp_path, limits=ExecutionLimits(max_tokens=100, max_cost_cny=Decimal("1"))
    )
    ledger = session.ledger
    ledger.reserve(
        session.run_id,
        session.epoch,
        "research",
        "model",
        "worker",
        75,
        750_000,
        research=True,
    )
    with pytest.raises(ExecutionStopped, match="research_token_limit"):
        ledger.reserve(
            session.run_id,
            session.epoch,
            "more",
            "model",
            "worker",
            1,
            1,
            research=True,
        )
    ledger.reserve(
        session.run_id,
        session.epoch,
        "verification",
        "model",
        "",
        25,
        250_000,
        research=False,
    )
    assert ledger.status(session.run_id)["remaining_tokens"] == 0
    await session.close("completed")


@pytest.mark.parametrize("concurrency", [1, 2, 3])
async def test_native_delegation_pool_bounds_six_units_and_persists_all_model_usage(
    tmp_path, concurrency
):
    scenario = Scenario(tmp_path)
    scenario.delay = 0.25

    def factory(settings, **kwargs):
        from langchain_core.runnables import RunnableLambda

        return build_graph(
            scenario.collector,
            scenario.collector,
            RunnableLambda(scenario.planner),
            RunnableLambda(scenario.writer),
            RunnableLambda(scenario.verifier),
            data_dir=tmp_path,
            research_model=NativeModel(copies=2),
            **kwargs,
        )

    async with ResearchRuntime(
        Settings(data_dir=tmp_path),
        limits=ExecutionLimits(max_concurrency=concurrency),
        prices=prices(tmp_path),
        graph_factory=factory,
    ) as runtime:
        handle = await runtime.start({**input_for(), "execution_mode": "research"})
        result = await runtime.wait(handle.run_id)
        assert result["status"] == "answered", result
        assert scenario.peak == concurrency
        status = await runtime.status(handle.run_id)
        assert status["model_calls"] == 14
        assert status["tokens"] == 14 * 12
        ledger = ExecutionControl(tmp_path).ledger()
        assert len(ledger.records(handle.run_id, "delegations")) == 6
        assert len(ledger.records(handle.run_id, "delegation_scopes")) == 6


async def test_pause_resumes_with_original_identity_budget_and_completed_evidence(
    tmp_path,
):
    scenario = Scenario(tmp_path, block="collect")
    async with ResearchRuntime(
        Settings(data_dir=tmp_path),
        prices=prices(tmp_path),
        graph_factory=scenario.graph,
    ) as runtime:
        handle = await runtime.start(
            {
                **input_for(),
                "execution_mode": "direct",
                "messages": [{"role": "user", "content": "比较三个内部恢复目标"}],
            }
        )
        async with asyncio.timeout(5):
            while not (tmp_path / "ready").exists():
                await asyncio.sleep(0.02)
        status = await runtime.pause(handle.run_id)
        assert status["state"] == "paused"
        spent = status["active_seconds"]
        await asyncio.sleep(0.05)
        assert (await runtime.status(handle.run_id))["active_seconds"] == spent
        scenario.resumed = True
        resumed = await runtime.resume(handle.run_id)
        assert resumed.run_id == handle.run_id
        assert (await runtime.wait(handle.run_id))["status"] == "answered"
        calls = [
            json.loads(line)
            for line in (tmp_path / "calls.jsonl").read_text().splitlines()
        ]
        assert sum(item.get("task") == "t1" for item in calls) == 1


async def test_committed_report_replays_without_new_models_or_publication(setup):
    directory, _, _, internal, web, planner, writer, verifier = setup

    def factory(settings, **kwargs):
        return build_graph(
            internal, web, planner, writer, verifier, data_dir=directory, **kwargs
        )

    async with ResearchRuntime(
        Settings(data_dir=directory), graph_factory=factory
    ) as runtime:
        handle = await runtime.start(input_for())
        first = await runtime.wait(handle.run_id)
        report = directory / "research_runs" / handle.run_id / "report.md"
        modified = report.stat().st_mtime_ns
        await runtime.resume(handle.run_id)
        second = await runtime.wait(handle.run_id)
        assert second["answer"] == first["answer"]
        assert report.stat().st_mtime_ns == modified
        assert (await runtime.cancel(handle.run_id))["state"] == "completed"


async def test_auto_escalates_verified_but_uncovered_direct_answer_only_once(setup):
    from langchain_core.runnables import RunnableLambda

    from research_assistant.models import (
        ReportSelection,
        ReportVerification,
        TaskVerdict,
    )

    directory, _, _, internal, web, planner, writer, verifier = setup
    generated, audited = [], []

    async def draft(messages):
        generated.append(1)
        return (
            ReportSelection() if len(generated) == 1 else await writer.ainvoke(messages)
        )

    async def audit(messages):
        audited.append(1)
        if len(audited) == 1:
            return ReportVerification(
                claims=[],
                tasks=[TaskVerdict(task_id="t1", covered=False)],
                conflicts_complete=True,
                conflicts_supported=True,
                has_relevant_answer=False,
            )
        return await verifier.ainvoke(messages)

    def factory(settings, **kwargs):
        return build_graph(
            internal,
            web,
            planner,
            RunnableLambda(draft),
            RunnableLambda(audit),
            data_dir=directory,
            research_model=NativeModel(),
            **kwargs,
        )

    async with ResearchRuntime(
        Settings(data_dir=directory), prices=prices(directory), graph_factory=factory
    ) as runtime:
        handle = await runtime.start(input_for())
        result = await runtime.wait(handle.run_id)
        assert result["status"] == "answered", result
        assert result["execution"]["strategy"] == "research"
        ledger = ExecutionControl(directory).ledger()
        assert len(ledger.records(handle.run_id, "delegations")) == 1
        assert ledger.records(handle.run_id, "routing")["escalated"] is True
        assert len(generated) == 2


async def test_hidden_summarization_call_uses_same_model_reservations(tmp_path):
    from langchain.agents import create_agent
    from langchain.agents.middleware import SummarizationMiddleware
    from langchain_core.messages import AIMessage

    session = new_session(tmp_path)
    requests = []

    def handler(request):
        requests.append(1)
        return httpx.Response(
            200,
            json={
                "id": f"reply-{len(requests)}",
                "object": "chat.completion",
                "created": 1,
                "model": "fake-chat",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "summary or answer",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "total_tokens": 12,
                },
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = BudgetedChatOpenAI(
            model="fake-chat",
            api_key="test",
            base_url="https://fake.invalid/v1",
            http_async_client=client,
            max_retries=0,
            disable_streaming=True,
        )
        agent = create_agent(
            model,
            middleware=[
                SummarizationMiddleware(
                    model=model, trigger=("messages", 2), keep=("messages", 1)
                )
            ],
        )
        token = SESSION.set(session)
        try:
            await agent.ainvoke(
                {
                    "messages": [
                        HumanMessage(content="earlier"),
                        AIMessage(content="prior answer"),
                        HumanMessage(content="current"),
                    ]
                }
            )
            assert len(requests) == 2
            assert session.ledger.status(session.run_id)["model_calls"] == 2
        finally:
            SESSION.reset(token)
            await session.close("completed")


async def test_missing_usage_keeps_entire_reservation(tmp_path):
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    session = new_session(tmp_path)
    payload = {"model": "fake-chat", "messages": []}
    bound = session.prices.input_bound(payload, 0)

    async def call():
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="done"))]
        )

    await session.model(payload, 0, call, 50)
    assert session.ledger.status(session.run_id)["tokens"] == bound + 50
    assert session.ledger.status(session.run_id)[
        "cost_micros_cny"
    ] == session.prices.model_cost(bound, 50)
    await session.close("completed")


async def test_resumed_draft_rejects_changed_snapshot_before_spending_or_publishing(
    tmp_path,
):
    scenario = Scenario(tmp_path, block="draft")
    async with ResearchRuntime(
        Settings(data_dir=tmp_path),
        prices=prices(tmp_path),
        graph_factory=scenario.graph,
    ) as runtime:
        handle = await runtime.start(
            {
                **input_for(),
                "execution_mode": "direct",
                "messages": [{"role": "user", "content": "比较三个内部恢复目标"}],
            }
        )
        async with asyncio.timeout(5):
            while not (tmp_path / "ready").exists():
                await asyncio.sleep(0.02)
        await runtime.pause(handle.run_id)
        scenario.snapshot.write_text("changed evidence")
        scenario.resumed = True
        await runtime.resume(handle.run_id)
        with pytest.raises(ValueError, match="snapshot_hash_mismatch"):
            await runtime.wait(handle.run_id)
        assert not (tmp_path / "research_runs" / handle.run_id / "report.md").exists()


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"n": 2}, "unsupported_billing_request"),
        ({"max_tokens": -1}, "invalid_output_limit"),
        ({"max_retries": 1}, "uncontrolled_model_transport"),
        ({"extra_body": {"max_tokens": 999999}}, "unsupported_billing_request"),
        (
            {"disable_streaming": False, "streaming": True},
            "streaming_transport_disabled",
        ),
    ],
)
async def test_model_transport_overrides_never_bypass_accounting(
    tmp_path, options, reason
):
    session = new_session(tmp_path)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = BudgetedChatOpenAI(
            model="fake-chat",
            api_key="test",
            base_url="https://fake.invalid/v1",
            http_async_client=client,
            **options,
        )
        token = SESSION.set(session)
        try:
            with pytest.raises(ExecutionStopped, match=reason):
                await model.ainvoke([HumanMessage(content="test")])
            assert not calls
            assert session.ledger.status(session.run_id)["model_calls"] == 0
        finally:
            SESSION.reset(token)
            await session.close("failed")


async def test_provider_usage_breach_is_recorded_truthfully_and_stops(tmp_path):
    session = new_session(tmp_path)
    ledger = session.ledger
    attempt = ledger.reserve(
        session.run_id,
        session.epoch,
        "provider-breach",
        "model",
        "",
        10,
        20,
        research=False,
    )
    with pytest.raises(ExecutionStopped, match="metering_bound_violated"):
        ledger.settle(
            session.run_id,
            session.epoch,
            "provider-breach",
            attempt,
            tokens=11,
            cost=21,
        )
    assert ledger.status(session.run_id)["tokens"] == 11
    assert ledger.status(session.run_id)["cost_micros_cny"] == 21
    assert ledger.cached(session.run_id, "provider-breach") is None
    await session.close("failed")


@pytest.mark.parametrize("status,attempts", [(429, 2), (503, 2), (401, 1)])
async def test_http_failures_have_bounded_explicit_retries(tmp_path, status, attempts):
    session = new_session(tmp_path)
    calls = []

    async def failing():
        calls.append(1)
        response = httpx.Response(
            status, request=httpx.Request("POST", "https://provider.invalid")
        )
        response.raise_for_status()

    with pytest.raises(httpx.HTTPStatusError):
        await session.tool("tavily", "failure", failing)
    assert len(calls) == attempts
    assert session.ledger.status(session.run_id)["searches"] == attempts
    assert (
        session.ledger.status(session.run_id)["cost_micros_cny"] == attempts * 100_000
    )
    await session.close("failed")


async def test_cancel_queued_native_units_never_dispatches_waiters(tmp_path):
    from langchain_core.runnables import RunnableLambda

    scenario = Scenario(tmp_path)
    scenario.delay = 10

    def factory(settings, **kwargs):
        return build_graph(
            scenario.collector,
            scenario.collector,
            RunnableLambda(scenario.planner),
            RunnableLambda(scenario.writer),
            RunnableLambda(scenario.verifier),
            data_dir=tmp_path,
            research_model=NativeModel(copies=2),
            **kwargs,
        )

    async with ResearchRuntime(
        Settings(data_dir=tmp_path), prices=prices(tmp_path), graph_factory=factory
    ) as runtime:
        task = await runtime.start({**input_for(), "execution_mode": "research"})
        async with asyncio.timeout(5):
            while scenario.active < 3:
                await asyncio.sleep(0.01)
        status = await asyncio.wait_for(runtime.cancel(task.run_id), 2)
        assert status["state"] == "cancelled"
        assert scenario.active == 0
        calls = [
            json.loads(line)
            for line in (tmp_path / "calls.jsonl").read_text().splitlines()
        ]
        assert sum(item["phase"] == "collect" for item in calls) == 3
        assert not (tmp_path / "research_runs" / task.run_id / "report.md").exists()


async def test_cancel_immediately_before_publication_blocks_late_report(
    setup, monkeypatch
):
    from threading import Event

    from research_assistant.execution import PHASE

    directory, _, _, internal, web, planner, writer, verifier = setup
    entered, release = Event(), Event()
    original = ExecutionLedger.status

    def held_status(ledger, run_id):
        result = original(ledger, run_id)
        if PHASE.get() == "render":
            entered.set()
            assert release.wait(5)
        return result

    monkeypatch.setattr(ExecutionLedger, "status", held_status)

    def factory(settings, **kwargs):
        return build_graph(
            internal, web, planner, writer, verifier, data_dir=directory, **kwargs
        )

    async with ResearchRuntime(
        Settings(data_dir=directory), graph_factory=factory
    ) as runtime:
        task = await runtime.start(input_for())
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            ledger = ExecutionControl(directory).ledger()
            await asyncio.to_thread(ledger.request, task.run_id, "cancel")
        finally:
            release.set()
        assert (await runtime.cancel(task.run_id))["state"] == "cancelled"
        assert not (directory / "research_runs" / task.run_id / "report.md").exists()
        assert await runtime.result(task.run_id) is None


async def test_dynamic_interrupt_resumes_with_command_and_same_run(setup):
    from langgraph.types import interrupt

    directory, _, _, internal, web, planner, writer, verifier = setup

    class PausingCollector:
        async def collect(self, task, registry):
            approved = interrupt({"stage": "before_source"})
            assert approved is True
            return await internal().collect(task, registry)

        async def aclose(self):
            pass

    def factory(settings, **kwargs):
        return build_graph(
            PausingCollector,
            web,
            planner,
            writer,
            verifier,
            data_dir=directory,
            **kwargs,
        )

    async with ResearchRuntime(
        Settings(data_dir=directory), graph_factory=factory
    ) as runtime:
        task = await runtime.start(input_for())
        await runtime.wait(task.run_id)
        assert (await runtime.status(task.run_id))["state"] == "paused"
        assert (
            await runtime.resume(task.run_id, resume_value=True)
        ).run_id == task.run_id
        assert (await runtime.wait(task.run_id))["status"] == "answered"


async def test_watchdog_storage_failure_stops_runner_instead_of_disabling_control(
    tmp_path, monkeypatch
):
    import sqlite3

    session = new_session(tmp_path)

    def unavailable(*args):
        raise sqlite3.OperationalError("database unavailable")

    runner = asyncio.create_task(asyncio.Event().wait())
    with monkeypatch.context() as patch:
        patch.setattr(session.ledger, "heartbeat", unavailable)
        await asyncio.wait_for(session.monitor(runner), 1)
        with pytest.raises(asyncio.CancelledError):
            await runner
        assert session.stop_reason == "execution_ledger_unavailable"
    await session.close("interrupted")
