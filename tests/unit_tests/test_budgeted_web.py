import asyncio

import httpx
import pytest
from test_execution_runtime import new_session

import research_assistant.web as web
from research_assistant.execution import SESSION
from research_assistant.policy import ExecutionLimits


@pytest.mark.parametrize("recover", [False, True])
async def test_search_timeout_uses_one_reserved_retry(tmp_path, monkeypatch, recover):
    monkeypatch.setattr(web, "FETCH_TIMEOUT", 0.01)
    session = new_session(tmp_path, limits=ExecutionLimits(tool_timeout=0.01))
    calls = []

    class Search:
        async def search(self, **kwargs):
            calls.append(kwargs)
            if recover and len(calls) == 2:
                return {"results": [{"url": "https://public.example/article"}]}
            await asyncio.Event().wait()

    collector = web.WebCollector(
        model=None, search_client=Search(), require_execution=True
    )
    token = SESSION.set(session)
    try:
        if recover:
            assert await collector._search("original source")
        else:
            with pytest.raises(TimeoutError):
                await collector._search("original source")
        assert len(calls) == 2
        status = session.ledger.status(session.run_id)
        assert status["searches"] == 2
        assert status["cost_micros_cny"] == 200_000
        assert status["reserved_cost_micros_cny"] == (100_000 if recover else 200_000)
    finally:
        SESSION.reset(token)
        await session.close("completed" if recover else "failed")


@pytest.mark.parametrize("status,attempts", [(429, 2), (503, 2), (401, 1)])
async def test_safe_fetch_wrapper_preserves_bounded_retry_classification(
    tmp_path, status, attempts
):
    session = new_session(tmp_path)
    calls = []

    async def resolve(host):
        return ["93.184.216.34"]

    def respond(request):
        calls.append(request)
        return httpx.Response(status, text="provider-private-body")

    collector = web.WebCollector(
        model=None, transport=httpx.MockTransport(respond), resolver=resolve
    )
    token = SESSION.set(session)
    try:
        with pytest.raises(web.WebCollectionError) as caught:
            await collector._fetch("https://public.example/article")
        assert "provider-private-body" not in str(caught.value)
        assert len(calls) == attempts
        with session.ledger._connect() as db:
            assert (
                db.execute(
                    "SELECT COUNT(*) FROM operations WHERE run_id=? AND kind='fetch'",
                    (session.run_id,),
                ).fetchone()[0]
                == attempts
            )
    finally:
        SESSION.reset(token)
        await session.close("failed")


async def test_search_cancellation_is_not_retried(tmp_path):
    session = new_session(tmp_path)
    entered = asyncio.Event()
    calls = []

    class Search:
        async def search(self, **kwargs):
            calls.append(kwargs)
            entered.set()
            await asyncio.Event().wait()

    token = SESSION.set(session)
    try:
        collector = web.WebCollector(
            model=None, search_client=Search(), require_execution=True
        )
        task = asyncio.create_task(collector._search("original source"))
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(calls) == 1
        assert session.ledger.status(session.run_id)["searches"] == 1
    finally:
        SESSION.reset(token)
        await session.close("interrupted")
