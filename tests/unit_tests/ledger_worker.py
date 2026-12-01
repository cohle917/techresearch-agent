"""Exercise the production ledger from independent, network-free processes."""

import argparse
import json
import sqlite3
import sys
import time
from decimal import Decimal
from pathlib import Path

from research_assistant.ledger import ExecutionLedger
from research_assistant.policy import ExecutionLimits, ExecutionStopped, PriceCard


def emit(payload: dict[str, object]) -> None:
    """Send a JSON control record without logging task content."""
    json.dump(payload, sys.stdout)
    sys.stdout.write("\n")
    sys.stdout.flush()


class ShortBusyLedger(ExecutionLedger):
    """Expose SQLite contention promptly unless writer admission prevents it."""

    def _connection(self) -> sqlite3.Connection:
        connection = super()._connection()
        connection.execute("PRAGMA busy_timeout=25")
        return connection


def hold(ledger: ExecutionLedger, run_id: str, duration: float) -> None:
    """Hold an uncommitted write until release or a test-owned process kill."""
    with ledger.transaction() as connection:
        connection.execute("UPDATE runs SET phase='held' WHERE run_id=?", (run_id,))
        emit({"ready": True})
        time.sleep(duration)


def reserve(ledger: ExecutionLedger, run_id: str, epoch: int, worker: str) -> None:
    """Race reservations without allowing subprocesses to reset task limits."""
    results: list[int | str] = []
    for index in range(20):
        try:
            results.append(
                ledger.reserve(
                    run_id,
                    epoch,
                    f"{worker}:{index}",
                    "model",
                    "",
                    1,
                    25_000,
                    research=False,
                )
            )
        except ExecutionStopped as error:
            results.append(error.reason)
    emit({"results": results})


def main() -> None:
    """Run only explicitly selected local test operations."""
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    parser.add_argument("mode", choices=["hold", "reserve", "create"])
    parser.add_argument("--run-id", default="")
    parser.add_argument("--epoch", type=int, default=0)
    parser.add_argument("--worker", default="")
    parser.add_argument("--duration", type=float, default=0.5)
    args = parser.parse_args()
    ledger = ShortBusyLedger(args.path)
    if args.mode == "hold":
        hold(ledger, args.run_id, args.duration)
    elif args.mode == "reserve":
        reserve(ledger, args.run_id, args.epoch, args.worker)
    else:
        run_id = ledger.create(
            args.worker,
            "research_assistant",
            {},
            ExecutionLimits(max_cost_cny=Decimal("1")),
            PriceCard(model="ledger-test"),
        )
        emit({"run_id": run_id})


if __name__ == "__main__":
    main()
