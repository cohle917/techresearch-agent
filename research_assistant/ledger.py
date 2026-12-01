"""Persist task ownership, billing reservations and replay-safe operation results."""

import json
import logging
import os
import sqlite3
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from uuid import uuid4

from research_assistant.locking import WriterQueue, process_writer
from research_assistant.policy import ExecutionLimits, ExecutionStopped, PriceCard

SCHEMA_VERSION = 1
logger = logging.getLogger(__name__)
_LOCKS: dict[Path, WriterQueue] = {}
_LOCKS_GUARD = Lock()
_WRITE_TIMEOUT = 5.0
TERMINAL = {"completed", "cancelled", "failed"}

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
 run_id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, entry TEXT NOT NULL,
 input_json TEXT NOT NULL, limits_json TEXT NOT NULL, prices_json TEXT NOT NULL,
 schema_version INTEGER NOT NULL, created REAL NOT NULL,
 state TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '', phase TEXT NOT NULL DEFAULT '',
 strategy TEXT NOT NULL DEFAULT 'auto', epoch INTEGER NOT NULL DEFAULT 0,
 owner TEXT NOT NULL DEFAULT '', pid INTEGER NOT NULL DEFAULT 0,
 lease_until REAL NOT NULL DEFAULT 0, heartbeat REAL NOT NULL DEFAULT 0,
 active_seconds REAL NOT NULL DEFAULT 0, checkpoint_id TEXT NOT NULL DEFAULT '',
 result_json TEXT
);
CREATE INDEX IF NOT EXISTS runs_thread ON runs(thread_id, created);
CREATE TABLE IF NOT EXISTS operations (
 run_id TEXT NOT NULL, op_key TEXT NOT NULL, attempt INTEGER NOT NULL,
 kind TEXT NOT NULL, scope TEXT NOT NULL, state TEXT NOT NULL,
 tokens INTEGER NOT NULL, cost INTEGER NOT NULL, result_json TEXT,
 PRIMARY KEY (run_id, op_key, attempt)
);
CREATE TABLE IF NOT EXISTS records (
 sequence INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
 category TEXT NOT NULL, record_key TEXT NOT NULL, value_json TEXT NOT NULL,
 UNIQUE (run_id, category, record_key)
);
"""


class ExecutionLedger:
    """Use short SQLite transactions; never hold a lock across network awaits."""

    def __init__(self, path: Path) -> None:
        """Initialize the application ledger separately from graph checkpoints."""
        self.path = path.resolve()
        with _LOCKS_GUARD:
            self._write_lock = _LOCKS.setdefault(self.path, WriterQueue())
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._writer():
            connection = self._connection()
            # Schema/journal initialization participates in the same cross-process
            # admission gate as reservations, heartbeats and publication.
            try:
                connection.execute("PRAGMA journal_mode=WAL")
                connection.executescript(SCHEMA)
            except BaseException:
                connection.close()
                raise
            # Keep WAL open across short transactions. Closing the last SQLite
            # connection checkpoints and removes WAL/SHM; on a Windows mount that
            # makes every heartbeat perform expensive checkpoint/file operations.
            self._close = weakref.finalize(self, connection.close)

    def close(self) -> None:
        """Release the idle WAL keeper when its owner has drained all work."""
        self._close()

    @contextmanager
    def _writer(self) -> Iterator[None]:
        deadline = time.monotonic() + _WRITE_TIMEOUT
        with self._write_lock.acquire(deadline):
            with process_writer(self.path, deadline=deadline):
                yield

    def _connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = self._connection()
        try:
            yield connection
        except sqlite3.OperationalError as error:
            logger.warning(
                "execution_sqlite_error code=%s",
                getattr(error, "sqlite_errorname", "unknown"),
            )
            raise
        finally:
            connection.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize check-and-reserve and publication against cancellation."""
        # Admit one writer across threads and processes before entering SQLite's
        # busy handler. No transaction body is replayed when admission times out.
        with self._writer():
            connection = self._connection()
            try:
                connection.execute("BEGIN IMMEDIATE")
                yield connection
                connection.commit()
            except BaseException as error:
                connection.rollback()
                if isinstance(error, sqlite3.OperationalError):
                    logger.warning(
                        "execution_sqlite_error code=%s",
                        getattr(error, "sqlite_errorname", "unknown"),
                        exc_info=True,
                    )
                raise
            finally:
                connection.close()

    def create(
        self,
        thread_id: str,
        entry: str,
        payload: dict[str, object],
        limits: ExecutionLimits,
        prices: PriceCard,
    ) -> str:
        """Issue a program-owned logical ID only for a new user request."""
        run_id = uuid4().hex
        with self.transaction() as connection:
            unfinished = connection.execute(
                "SELECT run_id FROM runs WHERE thread_id=? AND state NOT IN ('completed','cancelled','failed') LIMIT 1",
                (thread_id,),
            ).fetchone()
            if unfinished is not None:
                raise ExecutionStopped("thread_has_unfinished_task")
            connection.execute(
                "INSERT INTO runs(run_id,thread_id,entry,input_json,limits_json,"
                "prices_json,schema_version,created,state) VALUES(?,?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    thread_id,
                    entry,
                    json.dumps(payload, ensure_ascii=False),
                    limits.model_dump_json(),
                    prices.model_dump_json(),
                    SCHEMA_VERSION,
                    time.time(),
                    "interrupted",
                ),
            )
        return run_id

    def get(self, run_id: str) -> dict[str, object]:
        """Read durable task metadata without touching any external service."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
        if row is None:
            raise ExecutionStopped("unknown_task")
        return dict(row)

    def latest(self, thread_id: str) -> dict[str, object]:
        """Resolve the current logical task in a conversation thread."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE thread_id=? ORDER BY created DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
        if row is None:
            raise ExecutionStopped("unknown_thread")
        return dict(row)

    @staticmethod
    def _alive(pid: int) -> bool:
        try:
            os.kill(pid, 0)
            return pid > 0
        except (OSError, ValueError):
            return False

    def claim(self, run_id: str, owner: str) -> int:
        """Fence concurrent resumes and invalidate abandoned execution epochs."""
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None or row["schema_version"] != SCHEMA_VERSION:
                raise ExecutionStopped("incompatible_task_state")
            if row["state"] in TERMINAL:
                raise ExecutionStopped(f"task_{row['state']}")
            if (
                row["owner"]
                and self._alive(row["pid"])
                and row["lease_until"] > time.time()
            ):
                raise ExecutionStopped("task_already_running")
            epoch = row["epoch"] + 1
            # Charge at most one unrecorded heartbeat interval after a crash;
            # offline time never becomes active execution time.
            lost = (
                min(1.0, max(0.0, time.time() - row["heartbeat"]))
                if row["owner"]
                else 0
            )
            connection.execute(
                "UPDATE runs SET epoch=?,owner=?,pid=?,state='running',heartbeat=?,"
                "lease_until=?,active_seconds=active_seconds+? WHERE run_id=?",
                (
                    epoch,
                    owner,
                    os.getpid(),
                    time.time(),
                    time.time() + 10,
                    lost,
                    run_id,
                ),
            )
            # Unknown in-flight requests keep their entire reservation charged.
            connection.execute(
                "UPDATE operations SET state='unknown' WHERE run_id=? AND state='reserved'",
                (run_id,),
            )
        return epoch

    @staticmethod
    def check(connection: sqlite3.Connection, run_id: str, epoch: int) -> sqlite3.Row:
        """Reject cancelled, paused and superseded writers inside a transaction."""
        row = connection.execute(
            "SELECT * FROM runs WHERE run_id=?", (run_id,)
        ).fetchone()
        if row is None or row["epoch"] != epoch:
            raise ExecutionStopped("stale_execution")
        if row["state"] != "running":
            raise ExecutionStopped(f"task_{row['state']}")
        return row

    def heartbeat(self, run_id: str, epoch: int, elapsed: float) -> str:
        """Accumulate active time and observe control requests from other processes."""
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None or row["epoch"] != epoch:
                return "stale_execution"
            connection.execute(
                "UPDATE runs SET active_seconds=active_seconds+?,heartbeat=?,lease_until=? "
                "WHERE run_id=? AND epoch=?",
                (elapsed, time.time(), time.time() + 10, run_id, epoch),
            )
            limits = ExecutionLimits.model_validate_json(row["limits_json"])
            if row["state"] != "running":
                return str(row["state"])
            if row["active_seconds"] + elapsed >= limits.active_seconds:
                connection.execute(
                    "UPDATE runs SET reason='timeout' WHERE run_id=?", (run_id,)
                )
                return "timeout"
        return "running"

    def request(self, run_id: str, action: str) -> dict[str, object]:
        """Persist terminal cancellation or a resumable pause request."""
        if action not in {"pause", "cancel"}:
            raise ValueError("invalid_control_action")
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None:
                raise ExecutionStopped("unknown_task")
            if row["state"] not in TERMINAL:
                state = "cancelled" if action == "cancel" else "pause_requested"
                if action == "pause" and (
                    not row["owner"] or not self._alive(row["pid"])
                ):
                    state = "paused"
                connection.execute(
                    "UPDATE runs SET state=?,reason=? WHERE run_id=?",
                    (
                        state,
                        "user_cancelled" if action == "cancel" else "user_paused",
                        run_id,
                    ),
                )
        return self.status(run_id)

    def finish(
        self,
        run_id: str,
        epoch: int,
        state: str,
        reason: str = "",
        *,
        elapsed: float = 0,
        checkpoint_id: str | None = None,
    ) -> None:
        """Atomically flush final metadata and release the fenced execution lease."""
        with self.transaction() as connection:
            row = connection.execute(
                "SELECT * FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()
            if row is None or row["epoch"] != epoch:
                return
            if row["state"] in TERMINAL:
                state = row["state"]
                reason = row["reason"] or reason
            elif row["state"] == "pause_requested":
                state, reason = "paused", "user_paused"
            connection.execute(
                "UPDATE runs SET state=?,reason=CASE WHEN ?='' THEN reason ELSE ? END,"
                "owner='',pid=0,lease_until=0,active_seconds=active_seconds+?,"
                "checkpoint_id=COALESCE(?,checkpoint_id) WHERE run_id=? AND epoch=?",
                (state, reason, reason, elapsed, checkpoint_id, run_id, epoch),
            )

    def update(
        self, run_id: str, epoch: int, *, phase: str = "", strategy: str = ""
    ) -> None:
        """Expose progress while preserving the immutable task configuration."""
        with self.transaction() as connection:
            self.check(connection, run_id, epoch)
            connection.execute(
                "UPDATE runs SET phase=?,strategy=CASE WHEN ?='' THEN strategy ELSE ? END "
                "WHERE run_id=?",
                (phase, strategy, strategy, run_id),
            )

    def note(self, run_id: str, epoch: int, reason: str) -> None:
        """Retain a limit reason even when a graph converts an exception to an answer."""
        with self.transaction() as connection:
            self.check(connection, run_id, epoch)
            connection.execute(
                "UPDATE runs SET reason=? WHERE run_id=?", (reason, run_id)
            )

    def cached(self, run_id: str, key: str) -> object | None:
        """Return the last completed provider response for the same logical operation."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT result_json FROM operations WHERE run_id=? AND op_key=? "
                "AND state='settled' AND result_json IS NOT NULL ORDER BY attempt DESC LIMIT 1",
                (run_id, key),
            ).fetchone()
        return json.loads(row[0]) if row else None

    def reserve(
        self,
        run_id: str,
        epoch: int,
        key: str,
        kind: str,
        scope: str,
        tokens: int,
        cost: int,
        *,
        research: bool,
    ) -> int:
        """Atomically enforce shared cost, token, call, search and iteration caps."""
        if tokens < 0 or cost < 0:
            raise ExecutionStopped("invalid_reservation")
        with self.transaction() as connection:
            row = self.check(connection, run_id, epoch)
            limits = ExecutionLimits.model_validate_json(row["limits_json"])
            attempts = connection.execute(
                "SELECT COUNT(*) FROM operations WHERE run_id=? AND op_key=?",
                (run_id, key),
            ).fetchone()[0]
            if attempts >= 2:
                raise ExecutionStopped("retry_limit")
            used = connection.execute(
                "SELECT COALESCE(SUM(tokens),0),COALESCE(SUM(cost),0),"
                "SUM(CASE WHEN kind='model' THEN 1 ELSE 0 END),"
                "SUM(CASE WHEN kind='tavily' THEN 1 ELSE 0 END) FROM operations WHERE run_id=?",
                (run_id,),
            ).fetchone()
            fraction = limits.research_fraction if research else 1
            if used[0] + tokens > int(limits.max_tokens * fraction):
                raise ExecutionStopped(
                    "research_token_limit" if research else "token_limit"
                )
            if used[1] + cost > int(limits.cost_micros * fraction):
                raise ExecutionStopped(
                    "research_cost_limit" if research else "cost_limit"
                )
            if kind == "model" and (used[2] or 0) >= limits.max_model_calls:
                raise ExecutionStopped("model_call_limit")
            if kind == "tavily" and (used[3] or 0) >= limits.max_searches:
                raise ExecutionStopped("search_limit")
            if kind == "model" and research and scope:
                count = connection.execute(
                    "SELECT COUNT(*) FROM operations WHERE run_id=? AND kind='model' AND scope=?",
                    (run_id, scope),
                ).fetchone()[0]
                if count >= limits.max_iterations:
                    raise ExecutionStopped("iteration_limit")
            connection.execute(
                "INSERT INTO operations VALUES(?,?,?,?,?,'reserved',?,?,NULL)",
                (run_id, key, attempts + 1, kind, scope, tokens, cost),
            )
        return attempts + 1

    def settle(
        self,
        run_id: str,
        epoch: int,
        key: str,
        attempt: int,
        *,
        tokens: int | None = None,
        cost: int | None = None,
        result: object | None = None,
    ) -> None:
        """Commit a result and its charge before it can reach a checkpoint."""
        if (tokens is not None and tokens < 0) or (cost is not None and cost < 0):
            raise ExecutionStopped("invalid_usage_metadata")
        violation = False
        with self.transaction() as connection:
            self.check(connection, run_id, epoch)
            row = connection.execute(
                "SELECT tokens,cost FROM operations WHERE run_id=? AND op_key=? AND attempt=?",
                (run_id, key, attempt),
            ).fetchone()
            if row is None:
                raise ExecutionStopped("unknown_reservation")
            # A violated provider/tokenizer contract is never hidden by capping usage.
            if (tokens is not None and tokens > row[0]) or (
                cost is not None and cost > row[1]
            ):
                violation = True
            connection.execute(
                "UPDATE operations SET state=?,tokens=?,cost=?,result_json=? "
                "WHERE run_id=? AND op_key=? AND attempt=?",
                (
                    "overrun" if violation else "settled",
                    row[0] if tokens is None else tokens,
                    row[1] if cost is None else cost,
                    json.dumps(result, ensure_ascii=False)
                    if result is not None and not violation
                    else None,
                    run_id,
                    key,
                    attempt,
                ),
            )
        if violation:
            raise ExecutionStopped("metering_bound_violated")

    def put(
        self, run_id: str, epoch: int, category: str, key: str, value: object
    ) -> None:
        """Upsert an authoritative record only for the current execution epoch."""
        with self.transaction() as connection:
            self.check(connection, run_id, epoch)
            connection.execute(
                "INSERT INTO records(run_id,category,record_key,value_json) VALUES(?,?,?,?) "
                "ON CONFLICT(run_id,category,record_key) DO UPDATE SET value_json=excluded.value_json",
                (run_id, category, key, json.dumps(value, ensure_ascii=False)),
            )

    def records(self, run_id: str, category: str) -> dict[str, object]:
        """Load stable, insertion-ordered records for evidence and operation replay."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT record_key,value_json FROM records WHERE run_id=? AND category=? ORDER BY sequence",
                (run_id, category),
            ).fetchall()
        return {row[0]: json.loads(row[1]) for row in rows}

    def failure(self, run_id: str, epoch: int, kind: str) -> int:
        """Increment a provider's consecutive failure counter without lost updates."""
        with self.transaction() as connection:
            self.check(connection, run_id, epoch)
            row = connection.execute(
                "SELECT value_json FROM records WHERE run_id=? AND category='failures' AND record_key=?",
                (run_id, kind),
            ).fetchone()
            count = int(json.loads(row[0])) + 1 if row else 1
            connection.execute(
                "INSERT INTO records(run_id,category,record_key,value_json) VALUES(?,'failures',?,?) "
                "ON CONFLICT(run_id,category,record_key) DO UPDATE SET value_json=excluded.value_json",
                (run_id, kind, json.dumps(count)),
            )
        return count

    def status(self, run_id: str) -> dict[str, object]:
        """Return content-free progress, usage and remaining resource budgets."""
        row = self.get(run_id)
        limits = ExecutionLimits.model_validate_json(str(row["limits_json"]))
        with self._connect() as connection:
            totals = connection.execute(
                "SELECT COALESCE(SUM(tokens),0),COALESCE(SUM(cost),0),COUNT(*),"
                "COALESCE(SUM(CASE WHEN state='reserved' THEN cost ELSE 0 END),0),"
                "COALESCE(SUM(CASE WHEN kind='model' THEN 1 ELSE 0 END),0),"
                "COALESCE(SUM(CASE WHEN kind='tavily' THEN 1 ELSE 0 END),0),"
                "COALESCE(SUM(CASE WHEN state='reserved' THEN tokens ELSE 0 END),0),"
                "COALESCE(SUM(CASE WHEN state='unknown' THEN cost ELSE 0 END),0) "
                "FROM operations WHERE run_id=?",
                (run_id,),
            ).fetchone()
        return {
            **{
                key: row[key]
                for key in (
                    "run_id",
                    "thread_id",
                    "entry",
                    "state",
                    "reason",
                    "phase",
                    "strategy",
                    "checkpoint_id",
                )
            },
            "tokens": totals[0],
            "cost_micros_cny": totals[1],
            "reserved_cost_micros_cny": totals[3],
            "model_calls": totals[4],
            "searches": totals[5],
            "reserved_tokens": totals[6],
            "unknown_cost_micros_cny": totals[7],
            "remaining_tokens": max(0, limits.max_tokens - totals[0]),
            "remaining_cost_micros_cny": max(0, limits.cost_micros - totals[1]),
            "active_seconds": row["active_seconds"],
            "remaining_seconds": max(
                0, limits.active_seconds - float(str(row["active_seconds"]))
            ),
        }

    def set_checkpoint(self, run_id: str, epoch: int, checkpoint_id: str) -> None:
        """Expose the last durable graph checkpoint, including after cancellation."""
        with self.transaction() as connection:
            connection.execute(
                "UPDATE runs SET checkpoint_id=? WHERE run_id=? AND epoch=?",
                (checkpoint_id, run_id, epoch),
            )
