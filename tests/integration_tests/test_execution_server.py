"""Exercise the real local Agent Server with deterministic, non-cloud dependencies."""

import asyncio
import json
import os
import signal
import socket
import sys
from pathlib import Path

import httpx
import pytest

from research_assistant.ledger import ExecutionLedger

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_EXECUTION_SERVER_TESTS") != "1",
        reason="opt-in local Agent Server acceptance",
    ),
]


async def stop(process):
    if process.returncode is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            await asyncio.wait_for(process.wait(), 10)
        except TimeoutError:
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()


async def launch(directory, config, port, attempt):
    log = (directory / f"server-{attempt}.log").open("wb")
    env = {
        **os.environ,
        "EXECUTION_FIXTURE_DIR": str(directory),
        "EXECUTION_FIXTURE_BLOCK": "collect",
        "LANGSMITH_TRACING": "false",
        "LANGGRAPH_STRICT_MSGPACK": "true",
    }
    process = await asyncio.create_subprocess_exec(
        str(Path(sys.executable).with_name("langgraph")),
        "dev",
        "--config",
        str(config),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-browser",
        "--no-reload",
        cwd=directory,
        env=env,
        stdout=log,
        stderr=log,
        start_new_session=True,
    )
    log.close()
    try:
        async with httpx.AsyncClient() as client:
            async with asyncio.timeout(30):
                while True:
                    if process.returncode is not None:
                        pytest.fail((directory / f"server-{attempt}.log").read_text())
                    try:
                        if (
                            await client.get(f"http://127.0.0.1:{port}/ok", timeout=1)
                        ).status_code == 200:
                            return process
                    except httpx.HTTPError:
                        pass
                    await asyncio.sleep(0.2)
    except BaseException:
        await stop(process)
        raise


async def test_server_checkpoint_injection_three_entries_and_restart(
    tmp_path, record_property
):
    from langgraph_sdk import get_client

    directory = Path(
        os.getenv("EXECUTION_SERVER_ARTIFACT_DIR", str(tmp_path))
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    example = Path(__file__).resolve().parents[2]
    worker = example / "tests" / "unit_tests" / "runtime_worker.py"
    config = directory / "langgraph.json"
    config.write_text(
        json.dumps(
            {
                "dependencies": [str(example)],
                "graphs": {
                    "research_assistant": f"{worker}:server_main",
                    "research": f"{worker}:server_research",
                    "knowledge": f"{worker}:server_knowledge",
                },
            }
        )
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    process = await launch(directory, config, port, 1)
    report = {"cloud_services": False, "entries": []}
    client = get_client(url=f"http://127.0.0.1:{port}")
    try:
        thread = await client.threads.create()
        initial = await client.runs.create(
            thread["thread_id"],
            "research_assistant",
            input={
                "messages": [{"role": "user", "content": "比较三个内部恢复目标"}],
                "source_mode": "internal",
                "execution_mode": "direct",
            },
            durability="sync",
        )
        async with asyncio.timeout(20):
            while not (directory / "ready").exists():
                await asyncio.sleep(0.05)
        ledger = ExecutionLedger(directory / "execution.sqlite")
        logical = ledger.latest(thread["thread_id"])
        await client.runs.cancel(
            thread["thread_id"], initial["run_id"], wait=True, action="interrupt"
        )
        async with asyncio.timeout(5):
            while ledger.status(logical["run_id"])["state"] == "running":
                await asyncio.sleep(0.05)
        assert ledger.status(logical["run_id"])["state"] == "interrupted"
        await stop(process)
        (directory / "release").write_text("continue")
        process = await launch(directory, config, port, 2)
        resumed = await client.runs.wait(
            thread["thread_id"], "research_assistant", input=None, durability="sync"
        )
        assert resumed["run_id"] == logical["run_id"]
        assert resumed["status"] == "answered", resumed
        calls = [
            json.loads(line)
            for line in (directory / "calls.jsonl").read_text().splitlines()
        ]
        assert sum(item.get("task") == "t1" for item in calls) == 1
        report["restart_recovery"] = {
            "run_id": logical["run_id"],
            "completed_source_repeated": False,
            "status": ledger.status(logical["run_id"]),
        }
        for entry in ("research_assistant", "research", "knowledge"):
            thread = await client.threads.create()
            result = await client.runs.wait(
                thread["thread_id"],
                entry,
                input={
                    "messages": [{"role": "user", "content": "目标恢复时间是多少？"}],
                    "source_mode": "internal",
                    "execution_mode": "direct",
                },
                durability="sync",
            )
            assert result["status"] == "answered", result
            assert result["citations"]
            if entry == "research":
                assert "/final_report.md" in result["files"]
                assert result["citations"][0]["evidence"]["source_type"] == "web"
            if entry == "knowledge":
                assert "document_id" in result["citations"][0]
                assert "evidence" not in result["citations"][0]
            report["entries"].append(
                {
                    "entry": entry,
                    "status": result["status"],
                    "run_id": result["run_id"],
                    "execution": result["execution"],
                }
            )
        assert not (directory / "checkpoints.sqlite").exists()
    finally:
        await stop(process)
        await client.http.client.aclose()
        path = directory / "server-acceptance.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        record_property("server_acceptance_report", str(path))
