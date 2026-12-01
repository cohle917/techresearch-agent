"""Expose explicit file import, evidence search, and read-only diagnostics."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from knowledge_agent.config import Settings
from knowledge_agent.qdrant import QdrantStore
from knowledge_agent.storage import KnowledgeBase


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="导入内部文档并检索可追溯证据。")
    commands = parser.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="导入明确的文件路径；不递归遍历目录。")
    ingest.add_argument("paths", nargs="+", type=Path)
    search = commands.add_parser("search", help="返回检索片段及出处，不调用生成模型。")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=8)
    ask = commands.add_parser(
        "ask", help="直接在本地运行文档问答，无需启动 HTTP 服务。"
    )
    ask.add_argument("query")
    commands.add_parser("doctor", help="检查配置、连接、索引结构和云端推理。")
    return parser


def _emit(value: object) -> None:
    sys.stdout.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def main() -> int:
    """Run a command without importing the web agent or its API clients."""
    arguments = _parser().parse_args()
    try:
        settings = Settings.from_env()
        settings.require_qdrant()
        if arguments.command == "doctor":
            return _doctor(settings)
        if arguments.command == "ask":
            return asyncio.run(_ask(arguments.query))
        with KnowledgeBase(settings) as repository:
            if arguments.command == "search":
                _emit(
                    [
                        item.model_dump(mode="json")
                        for item in repository.search(
                            arguments.query, limit=arguments.limit
                        )
                    ]
                )
            else:
                return _ingest(repository, arguments.paths)
        return 0
    except Exception as error:
        sys.stderr.write(f"知识库操作失败：{_safe_error(error)}\n")
        return 1


def _safe_error(error: Exception) -> str:
    # Provider exceptions may contain request data; only controlled errors have details.
    from knowledge_agent.catalog import IntegrityError
    from knowledge_agent.chunking import TokenizationError
    from knowledge_agent.config import ConfigurationError
    from knowledge_agent.parsing import ParsingError
    from knowledge_agent.qdrant import RemoteError

    controlled = (
        IntegrityError,
        TokenizationError,
        ConfigurationError,
        ParsingError,
        RemoteError,
        FileNotFoundError,
    )
    return str(error) if isinstance(error, controlled) else type(error).__name__


def _doctor(settings: Settings) -> int:
    store = QdrantStore(settings)
    try:
        report = store.doctor()
        _emit(report)
        return 0 if report["status"] == "ready" else 1
    finally:
        store.close()


async def _ask(question: str) -> int:
    from knowledge_agent.graph import make_graph

    graph = await make_graph({})
    result = await graph.ainvoke({"messages": [{"role": "user", "content": question}]})
    _emit({key: result[key] for key in ("answer", "citations", "status")})
    return 1 if result["status"] == "error" else 0


def _ingest(repository: KnowledgeBase, paths: list[Path]) -> int:
    failed = False
    for path in paths:
        try:
            result = repository.ingest(path)
            _emit({"file": str(path), **result.model_dump(mode="json")})
        except Exception as error:
            failed = True
            # Continue other explicitly supplied files, without logging document contents.
            _emit(
                {
                    "file": str(path),
                    "status": "failed",
                    "error_type": type(error).__name__,
                    "message": _safe_error(error),
                }
            )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
