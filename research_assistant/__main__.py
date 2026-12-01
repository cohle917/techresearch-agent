"""Start, inspect and control research tasks without a separate queue service."""

import argparse
import asyncio
import json
import sys

from knowledge_agent.config import Settings
from research_assistant.ledger import ExecutionLedger
from research_assistant.policy import ExecutionStopped
from research_assistant.runtime import ResearchRuntime


def parser() -> argparse.ArgumentParser:
    """Expose both embedded SDK and existing Studio server execution."""
    root = argparse.ArgumentParser(description="持久化研究任务控制")
    root.add_argument("--server-url", help="可选：使用既有 LangGraph/Studio 服务")
    commands = root.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start")
    start.add_argument("question")
    start.add_argument(
        "--entry",
        choices=["research_assistant", "research", "knowledge"],
        default="research_assistant",
    )
    start.add_argument(
        "--source-mode", choices=["internal", "web", "hybrid"], default="hybrid"
    )
    start.add_argument(
        "--execution-mode", choices=["auto", "direct", "research"], default="auto"
    )
    for command in ("status", "pause", "cancel", "resume"):
        item = commands.add_parser(command)
        item.add_argument("run_id")
        if command == "resume":
            item.add_argument("--resume-value", help="动态 interrupt() 的 JSON 恢复值")
    return root


def emit(value: object) -> None:
    """Flush task IDs before waiting so another shell can cancel immediately."""
    sys.stdout.write(json.dumps(value, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


async def server(arguments: argparse.Namespace, settings: Settings) -> None:
    """Use the server's run API; never open its checkpoint database directly."""
    from langgraph_sdk import get_client

    client = get_client(url=arguments.server_url)
    ledger = ExecutionLedger(settings.data_dir / "execution.sqlite")
    try:
        if arguments.command == "start":
            thread = await client.threads.create()
            created = await client.runs.create(
                thread["thread_id"],
                arguments.entry,
                input={
                    "messages": [{"role": "user", "content": arguments.question}],
                    "source_mode": arguments.source_mode,
                    "execution_mode": arguments.execution_mode,
                },
                durability="sync",
            )
            emit({"thread_id": thread["thread_id"], "server_run_id": created["run_id"]})
            async with asyncio.timeout(10):
                while True:
                    try:
                        row = await asyncio.to_thread(
                            ledger.latest, thread["thread_id"]
                        )
                        break
                    except ExecutionStopped:
                        await asyncio.sleep(0.1)
            emit({"run_id": row["run_id"], "thread_id": row["thread_id"]})
            await client.runs.join(thread["thread_id"], created["run_id"])
            result = (await client.threads.get_state(thread["thread_id"]))["values"]
            allowed = {
                "messages",
                "run_id",
                "answer",
                "status",
                "citations",
                "coverage",
                "conflicts",
                "execution",
                "files",
            }
            emit({key: value for key, value in result.items() if key in allowed})
            return
        row = await asyncio.to_thread(ledger.get, arguments.run_id)
        if arguments.command == "resume":
            if row["state"] in {"cancelled", "failed"}:
                raise ExecutionStopped(f"task_{row['state']}")
            command = (
                {"resume": json.loads(arguments.resume_value)}
                if arguments.resume_value
                else None
            )
            emit(
                await client.runs.wait(
                    str(row["thread_id"]),
                    str(row["entry"]),
                    input=None,
                    command=command,
                    durability="sync",
                )
            )
            return
        if arguments.command in {"pause", "cancel"}:
            runtime = ResearchRuntime(settings)
            emit(await getattr(runtime, arguments.command)(arguments.run_id))
        else:
            emit(await asyncio.to_thread(ledger.status, arguments.run_id))
    finally:
        await client.http.client.aclose()


async def run(arguments: argparse.Namespace) -> None:
    """Dispatch one local or server control command."""
    settings = Settings.from_env()
    if arguments.server_url:
        await server(arguments, settings)
        return
    if arguments.command in {"status", "pause", "cancel"}:
        emit(
            await getattr(ResearchRuntime(settings), arguments.command)(
                arguments.run_id
            )
        )
        return
    async with ResearchRuntime(settings) as runtime:
        if arguments.command == "start":
            handle = await runtime.start(
                {
                    "messages": [{"role": "user", "content": arguments.question}],
                    "source_mode": arguments.source_mode,
                    "execution_mode": arguments.execution_mode,
                },
                entry=arguments.entry,
            )
        elif arguments.command == "resume":
            value = (
                json.loads(arguments.resume_value) if arguments.resume_value else None
            )
            handle = await runtime.resume(arguments.run_id, resume_value=value)
        else:
            method = getattr(runtime, arguments.command)
            emit(await method(arguments.run_id))
            return
        emit({"run_id": handle.run_id, "thread_id": handle.thread_id})
        emit(await runtime.wait(handle.run_id))


def main() -> int:
    """Return controlled errors without leaking provider request bodies."""
    try:
        asyncio.run(run(parser().parse_args()))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception as error:
        emit(
            {
                "error": error.reason
                if isinstance(error, ExecutionStopped)
                else type(error).__name__
            }
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
