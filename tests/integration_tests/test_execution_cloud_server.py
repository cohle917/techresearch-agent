"""Validate production graph factories through the local Studio server API."""

import asyncio
import json
import os
import socket
from pathlib import Path

import pytest
from langgraph_sdk import get_client
from test_execution_server import launch, stop

from knowledge_agent.config import Settings
from research_assistant.ledger import ExecutionLedger

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_EXECUTION_CLOUD_SERVER_TESTS") != "1",
        reason="opt-in paid production server acceptance",
    ),
]


async def test_production_server_restarts_and_calls_three_entries(
    tmp_path, record_property
):
    settings = Settings.from_env()
    directory = Path(
        os.getenv("EXECUTION_CLOUD_SERVER_ARTIFACT_DIR", str(tmp_path))
    ).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    example = Path(__file__).resolve().parents[2]
    config = directory / "langgraph.json"
    config.write_text(
        json.dumps(
            {
                "dependencies": [str(example)],
                "graphs": {
                    "research_assistant": str(
                        example / "research_assistant" / "graph.py"
                    )
                    + ":make_graph",
                    "research": str(example / "research_agent" / "entry.py")
                    + ":make_graph",
                    "knowledge": str(example / "knowledge_agent" / "graph.py")
                    + ":make_graph",
                },
                "env": str(example / ".env"),
            }
        )
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    process = await launch(directory, config, port, 1)
    client = get_client(url=f"http://127.0.0.1:{port}")
    ledger = ExecutionLedger(settings.data_dir / "execution.sqlite")
    report = {"cloud_services": True, "entries": []}
    try:
        thread = await client.threads.create()
        run = await client.runs.create(
            thread["thread_id"],
            "knowledge",
            input={
                "messages": [
                    {
                        "role": "user",
                        "content": "分别给出内部文档中的 RTO 与 RPO，并说明两者的区别。",
                    }
                ],
                "execution_mode": "direct",
            },
            durability="sync",
        )
        async with asyncio.timeout(100):
            while True:
                try:
                    row = ledger.latest(thread["thread_id"])
                    status = ledger.status(str(row["run_id"]))
                    if status["model_calls"] or status["state"] in {
                        "completed",
                        "failed",
                    }:
                        break
                except Exception:
                    pass
                await asyncio.sleep(0.1)
        logical_id = str(row["run_id"])
        if status["state"] not in {"completed", "failed"}:
            await client.runs.cancel(
                thread["thread_id"], run["run_id"], wait=True, action="interrupt"
            )
            async with asyncio.timeout(5):
                while ledger.get(logical_id)["owner"]:
                    await asyncio.sleep(0.1)
        report["before_restart"] = ledger.status(logical_id)
        await stop(process)
        process = await launch(directory, config, port, 2)
        if report["before_restart"]["state"] != "failed":
            result = await client.runs.wait(
                thread["thread_id"], "knowledge", input=None, durability="sync"
            )
            assert result["run_id"] == logical_id
            report["recovered_status"] = result["status"]
        report["after_restart"] = ledger.status(logical_id)
        with ledger._connect() as connection:
            report["unknown_model_attempts_after_restart"] = connection.execute(
                "SELECT COUNT(*) FROM operations WHERE run_id=? AND kind='model' AND state='unknown'",
                (logical_id,),
            ).fetchone()[0]
        for entry in ("research_assistant", "research", "knowledge"):
            mode = "internal" if entry == "knowledge" else "web"
            question = (
                "内部文档规定的 RTO 是多少？"
                if mode == "internal"
                else "根据 https://www.rfc-editor.org/rfc/rfc8259.txt#section-8.1 ，JSON 跨系统交换使用什么编码？"
            )
            thread = await client.threads.create()
            result = await client.runs.wait(
                thread["thread_id"],
                entry,
                input={
                    "messages": [{"role": "user", "content": question}],
                    "source_mode": mode,
                    "execution_mode": "direct",
                },
                durability="sync",
            )
            report["entries"].append(
                {
                    "entry": entry,
                    "status": result["status"],
                    "citations": len(result["citations"]),
                    "execution": ledger.status(result["run_id"]),
                }
            )
    finally:
        await stop(process)
        await client.http.client.aclose()
        filename = directory / "cloud-server-results.json"
        filename.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        record_property("cloud_server_report", str(filename))
    assert report.get("recovered_status") in {"answered", "partial"}, report
    assert (
        report["after_restart"]["tokens"] >= report["before_restart"]["tokens"] > 0
    ), report
    assert (
        report["after_restart"]["model_calls"] > report["before_restart"]["model_calls"]
    ), report
    if report["before_restart"]["reserved_tokens"]:
        assert report["unknown_model_attempts_after_restart"] >= 1, report
    for entry in report["entries"]:
        assert entry["status"] in {"answered", "partial"} and entry["citations"], entry
