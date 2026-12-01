import asyncio
import json
import sqlite3
import sys
import time
from decimal import Decimal
from pathlib import Path

import pytest
from ledger_worker import ShortBusyLedger

import research_assistant.ledger as ledger_module
from research_assistant.ledger import ExecutionLedger
from research_assistant.policy import ExecutionLimits, ExecutionStopped, PriceCard

WORKER = Path(__file__).with_name("ledger_worker.py")


def create_task(directory: Path) -> tuple[ExecutionLedger, str, int]:
    ledger = ShortBusyLedger(directory / "execution.sqlite")
    run_id = ledger.create(
        "thread",
        "research_assistant",
        {},
        ExecutionLimits(max_tokens=40, max_cost_cny=Decimal("1"), max_model_calls=100),
        PriceCard(model="ledger-test"),
    )
    return ledger, run_id, ledger.claim(run_id, "test-owner")


async def launch(path: Path, mode: str, *arguments: str) -> asyncio.subprocess.Process:
    return await asyncio.create_subprocess_exec(
        sys.executable,
        str(WORKER),
        str(path),
        mode,
        *arguments,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def ready(process: asyncio.subprocess.Process) -> None:
    assert process.stdout is not None
    async with asyncio.timeout(10):
        line = await process.stdout.readline()
    assert line and json.loads(line)["ready"], line


async def finish(process: asyncio.subprocess.Process) -> dict[str, object]:
    # FULL-durability commits on the WSL Windows mount can make a whole batch
    # slow. Each individual production writer still has its five-second gate.
    async with asyncio.timeout(45):
        output, errors = await process.communicate()
    assert process.returncode == 0, errors.decode()
    return json.loads(output) if output else {}


async def stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        process.kill()
    await process.communicate()


@pytest.mark.parametrize("operation", ["initialize", "transaction"])
async def test_writer_waits_for_other_process_before_sqlite_busy_handler(
    tmp_path, operation
):
    ledger, run_id, epoch = create_task(tmp_path)
    holder = await launch(ledger.path, "hold", "--run-id", run_id, "--duration", "0.6")
    try:
        await ready(holder)
        async with asyncio.timeout(5):
            if operation == "initialize":
                await asyncio.to_thread(ShortBusyLedger, ledger.path)
            else:
                await asyncio.to_thread(
                    ledger.put, run_id, epoch, "writes", "after-holder", True
                )
        await finish(holder)
        assert ledger.get(run_id)["phase"] == "held"
        if operation == "transaction":
            assert ledger.records(run_id, "writes") == {"after-holder": True}
    finally:
        await stop(holder)


async def test_writer_admission_timeout_is_bounded_and_does_not_replay_body(
    tmp_path, monkeypatch
):
    ledger, run_id, _ = create_task(tmp_path)
    holder = await launch(ledger.path, "hold", "--run-id", run_id, "--duration", "10")
    try:
        await ready(holder)
        monkeypatch.setattr(ledger_module, "_WRITE_TIMEOUT", 0.1)
        started = time.monotonic()
        with pytest.raises(ExecutionStopped, match="^ledger_busy$"):
            with ledger.transaction():
                pytest.fail("A waiting writer entered the transaction body")
        assert time.monotonic() - started < 1
    finally:
        await stop(holder)


async def test_process_kill_releases_writer_and_rolls_back_uncommitted_work(tmp_path):
    ledger, run_id, epoch = create_task(tmp_path)
    holder = await launch(ledger.path, "hold", "--run-id", run_id, "--duration", "10")
    try:
        await ready(holder)
        assert ledger.get(run_id)["phase"] == ""
        await stop(holder)
        await asyncio.to_thread(ledger.put, run_id, epoch, "writes", "after-kill", True)
        assert ledger.get(run_id)["phase"] == ""
        assert ledger.records(run_id, "writes") == {"after-kill": True}
    finally:
        await stop(holder)


async def test_independent_processes_share_frozen_reservation_limits(tmp_path):
    ledger, run_id, epoch = create_task(tmp_path)
    workers = []
    try:
        for index in range(4):
            workers.append(
                await launch(
                    ledger.path,
                    "reserve",
                    "--run-id",
                    run_id,
                    "--epoch",
                    str(epoch),
                    "--worker",
                    str(index),
                )
            )
        results = await asyncio.gather(*(finish(worker) for worker in workers))
        attempts = [value for result in results for value in result["results"]]
        assert attempts.count(1) == 40
        assert attempts.count("token_limit") == 40
        status = ledger.status(run_id)
        assert status["tokens"] == 40
        assert status["reserved_tokens"] == 40
        assert status["cost_micros_cny"] == 1_000_000
        assert status["remaining_cost_micros_cny"] == 0
    finally:
        await asyncio.gather(*(stop(worker) for worker in workers))


async def test_concurrent_schema_initialization_preserves_all_new_tasks(tmp_path):
    path = tmp_path / "new.sqlite"
    workers = []
    try:
        for index in range(4):
            workers.append(await launch(path, "create", "--worker", str(index)))
        results = await asyncio.gather(*(finish(worker) for worker in workers))
        assert len({result["run_id"] for result in results}) == 4
        with sqlite3.connect(path) as connection:
            assert connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 4
            assert connection.execute("PRAGMA quick_check").fetchone()[0] == "ok"
    finally:
        await asyncio.gather(*(stop(worker) for worker in workers))
