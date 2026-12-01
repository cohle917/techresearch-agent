import asyncio
import json
import sys
from pathlib import Path

import pytest

WORKER = Path(__file__).with_name("runtime_worker.py")


@pytest.mark.parametrize("phase", ["collect", "draft", "verify", "delegate", "publish"])
async def test_killed_process_resumes_same_task_without_repeating_completed_work(
    tmp_path, phase
):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        str(WORKER),
        str(tmp_path),
        "--block",
        phase,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    resumed = None
    try:
        async with asyncio.timeout(20):
            while not (tmp_path / "ready").exists():
                if process.returncode is not None:
                    _, errors = await process.communicate()
                    pytest.fail(errors.decode())
                await asyncio.sleep(0.05)
        handle = json.loads((tmp_path / "handle.json").read_text())
        report_path = tmp_path / "research_runs" / handle["run_id"] / "report.md"
        published_time = report_path.stat().st_mtime_ns if phase == "publish" else None
        process.kill()
        await process.communicate()
        resumed = await asyncio.create_subprocess_exec(
            sys.executable,
            str(WORKER),
            str(tmp_path),
            "--resume",
            handle["run_id"],
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        async with asyncio.timeout(20):
            _, errors = await resumed.communicate()
        assert resumed.returncode == 0, errors.decode()
        output = json.loads((tmp_path / "worker-result.json").read_text())
        assert output["result"]["run_id"] == handle["run_id"]
        assert output["result"]["status"] == "answered", output
        assert output["status"]["state"] == "completed"
        if phase == "publish":
            assert report_path.stat().st_mtime_ns == published_time
        assert output["status"]["remaining_tokens"] <= 64_000
        calls = [
            json.loads(line)
            for line in (tmp_path / "calls.jsonl").read_text().splitlines()
        ]
        assert sum(item.get("task") == "t1" for item in calls) == 1
        assert sum(item.get("phase") == "plan" for item in calls) == 1
        if phase == "verify":
            assert sum(item.get("phase") == "draft" for item in calls) == 1
        if phase == "delegate":
            assert 1 <= output["status"]["model_calls"] <= 24
            assert 0 < output["peak"] <= 3
    finally:
        if process.returncode is None:
            process.kill()
            await process.communicate()
        if resumed is not None and resumed.returncode is None:
            resumed.kill()
            await resumed.communicate()
