"""Record real SDK calls without reingesting or modifying the knowledge catalog."""

import asyncio
import json
import os
from pathlib import Path

import pytest

from knowledge_agent.config import Settings
from research_assistant.diagnostics import failure_details
from research_assistant.ledger import ExecutionLedger
from research_assistant.runtime import ResearchRuntime

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_EXECUTION_CLOUD_TESTS") != "1",
        reason="opt-in paid cloud acceptance",
    ),
]


async def test_three_production_sdk_entries(record_property):
    settings = Settings.from_env().model_copy(update={"knowledge_tracing": False})
    directory = Path(
        os.getenv(
            "EXECUTION_CLOUD_ARTIFACT_DIR",
            str(settings.data_dir / "acceptance" / "execution-cloud"),
        )
    )
    directory.mkdir(parents=True, exist_ok=True)
    requests = {
        "knowledge": {
            "source_mode": "internal",
            "execution_mode": "direct",
            "messages": [
                {"role": "user", "content": "内部文档规定的目标恢复时间（RTO）是多少？"}
            ],
        },
        "research": {
            "source_mode": "web",
            "execution_mode": "direct",
            "messages": [
                {
                    "role": "user",
                    "content": "RFC 8259 要求跨系统交换的 JSON 文本使用什么编码？请检索 RFC Editor 的原文。",
                }
            ],
        },
        "research_assistant": {
            "source_mode": "hybrid",
            "execution_mode": "research",
            "messages": [
                {
                    "role": "user",
                    "content": "分别查明内部文档规定的目标恢复时间（RTO），以及 https://www.rfc-editor.org/rfc/rfc8259.txt#section-8.1 规定的跨系统 JSON 编码；分别引用来源。来源失败时只报告有证据的部分，并明确未覆盖的问题。",
                }
            ],
        },
    }
    reports = []
    runtime_failure = None
    try:
        async with ResearchRuntime(settings) as runtime:

            async def execute(entry, payload):
                # Record identity before start: startup failure must not discard
                # either this entry or the successful siblings in the batch.
                report = {"entry": entry}
                reports.append(report)
                handle = None
                try:
                    handle = await runtime.start(payload, entry=entry)
                    report.update(run_id=handle.run_id, thread_id=handle.thread_id)
                    result = await runtime.wait(handle.run_id)
                    report.update(
                        status=result["status"], citations=len(result["citations"])
                    )
                except Exception as error:
                    report["exception"] = failure_details(error)
                finally:
                    if handle is not None:
                        try:
                            report["execution"] = await runtime.status(handle.run_id)
                            report.update(
                                await asyncio.to_thread(_audit, settings, handle.run_id)
                            )
                        except Exception as error:
                            report["audit_exception"] = failure_details(error)

            await asyncio.gather(
                *(execute(entry, payload) for entry, payload in requests.items())
            )
    except BaseException as error:
        runtime_failure = failure_details(error)
        raise
    finally:
        report_file = directory / "sdk-cloud-results.json"
        report_file.write_text(
            json.dumps(
                {
                    "cloud_services": True,
                    "ledger": str(settings.data_dir / "execution.sqlite"),
                    "checkpoint": str(settings.data_dir / "checkpoints.sqlite"),
                    "entries": reports,
                    "runtime_exception": runtime_failure,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        record_property("execution_cloud_report", str(report_file))
    assert len(reports) == len(requests)
    for report in reports:
        assert "exception" not in report and "audit_exception" not in report, report
        assert report.get("status") in {"answered", "partial"} and report.get(
            "citations", 0
        ), report
        assert report["execution"]["state"] == "completed", report
        if report["entry"] == "research_assistant":
            assert report["delegated_units"] >= 2, report
        if report["entry"] == "research":
            assert any(item["kind"] == "tavily" for item in report["operations"]), (
                report
            )


def _audit(settings, run_id):
    ledger = ExecutionLedger(settings.data_dir / "execution.sqlite")
    with ledger._connect() as connection:
        operations = [
            dict(row)
            for row in connection.execute(
                "SELECT kind,state,COUNT(*) AS calls,SUM(tokens) AS tokens,SUM(cost) AS cost_micros_cny "
                "FROM operations WHERE run_id=? GROUP BY kind,state",
                (run_id,),
            )
        ]
    return {
        "delegated_units": len(ledger.records(run_id, "delegations")),
        "operations": operations,
    }
