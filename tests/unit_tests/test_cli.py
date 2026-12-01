"""Exercise local commands without a model key, web dependency, or HTTP server."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from knowledge_agent.__main__ import main
from knowledge_agent.config import Settings
from knowledge_agent.parsing import ParsingError


def test_doctor_reports_missing_config_without_credentials(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "knowledge_agent.__main__.Settings.from_env", lambda: Settings()
    )
    monkeypatch.setattr(sys, "argv", ["knowledge_agent", "doctor"])
    assert main() == 1
    assert "QDRANT_URL" in capsys.readouterr().err


def test_ask_runs_locally_and_returns_citations(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    class Graph:
        async def ainvoke(self, inputs: dict[str, object]) -> dict[str, object]:
            return {
                "answer": "有出处的回答 [1]",
                "citations": [{"number": 1}],
                "status": "answered",
            }

    async def factory(config: object) -> Graph:
        return Graph()

    settings = Settings(qdrant_url="https://example.qdrant.io", qdrant_api_key="secret")
    monkeypatch.setattr("knowledge_agent.__main__.Settings.from_env", lambda: settings)
    monkeypatch.setattr("knowledge_agent.graph.make_graph", factory)
    monkeypatch.setattr(sys, "argv", ["knowledge_agent", "ask", "年假几天？"])
    assert main() == 0
    assert json.loads(capsys.readouterr().out)["citations"] == [{"number": 1}]


def test_import_batch_reports_clear_parse_error_and_continues(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from knowledge_agent.__main__ import _ingest

    class Repository:
        def ingest(self, path: Path) -> SimpleNamespace:
            if path.name == "scan.pdf":
                raise ParsingError(
                    "PDF page 2 has no extractable text; OCR is required."
                )
            return SimpleNamespace(model_dump=lambda **kwargs: {"status": "indexed"})

    assert _ingest(Repository(), [Path("scan.pdf"), Path("valid.txt")]) == 1
    output = capsys.readouterr().out
    assert "OCR is required" in output and "indexed" in output
