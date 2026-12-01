"""Run a network-free research graph in a separate, killable acceptance process."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from threading import Lock

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, message_to_dict
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

from knowledge_agent.config import Settings
from knowledge_agent.models import SourceLocation
from knowledge_agent.quotations import SpanReference
from research_assistant.execution import current_session
from research_assistant.graph import build_graph
from research_assistant.models import (
    ClaimVerdict,
    CollectionResult,
    InternalEvidence,
    ReportSelection,
    ReportVerification,
    ResearchPlan,
    ResearchTask,
    SelectedReportClaim,
    TaskVerdict,
    WebEvidence,
)
from research_assistant.policy import PriceCard
from research_assistant.runtime import ResearchRuntime

_CALLS_LOCK = Lock()


def append(directory, value):
    with _CALLS_LOCK, (directory / "calls.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value) + "\n")


class NativeModel(BaseChatModel):
    """Exercise real Deep Agents delegation with deterministic, metered responses."""

    copies: int = 1

    @property
    def _llm_type(self):
        return "native-research-test"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, *args, **kwargs):
        raise AssertionError("async only")

    async def _agenerate(self, messages, **kwargs):
        session = current_session()
        worker = "Research one assigned topic" in messages[0].text
        if messages[-1].type == "tool":
            response = AIMessage(
                content="complete",
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
            )
        elif worker:
            data = json.loads(messages[-1].text)
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "collect_evidence",
                        "id": f"collect-{data['task_id']}",
                        "args": {
                            "task_id": data["task_id"],
                            "source": "internal",
                            "query": data["query"],
                        },
                    }
                ],
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
            )
        else:
            data = json.loads(messages[-1].text)["coverage"]
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "id": f"delegate-{item['task_id']}-{copy}",
                        "args": {
                            "subagent_type": "general-purpose",
                            "description": json.dumps(
                                {
                                    "task_id": item["task_id"],
                                    "query": f"{item['internal_query']} variant {copy}",
                                }
                            ),
                        },
                    }
                    for copy in range(self.copies)
                    for item in data["tasks"]
                ],
                usage_metadata={
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "total_tokens": 12,
                },
            )

        async def call():
            return ChatResult(generations=[ChatGeneration(message=response)])

        return await session.model(
            {
                "model": "fake-chat",
                "messages": [message_to_dict(item) for item in messages],
            },
            len(messages),
            call,
            256,
        )


class Scenario:
    def __init__(self, directory, block="", resumed=False):
        self.directory, self.block, self.resumed = directory, block, resumed
        self.snapshot = directory / "source.md"
        self.snapshot.write_text("目标恢复时间为4小时。", encoding="utf-8")
        self.active = self.peak = 0
        self.delay = 0.02

    async def pause_at(self, phase):
        if self.block == phase and not self.resumed:
            if phase in {"collect", "delegate"}:
                session = current_session()
                async with asyncio.timeout(10):
                    while not any(
                        key.startswith("t1:")
                        for key in await asyncio.to_thread(
                            session.ledger.records, session.run_id, "collections"
                        )
                    ):
                        await asyncio.sleep(0.02)
            await asyncio.to_thread((self.directory / "ready").write_text, phase)
            await asyncio.Event().wait()

    def collector(self, source="internal"):
        scenario = self

        class Collector:
            async def collect(self, task, registry):
                await asyncio.to_thread(
                    append,
                    scenario.directory,
                    {"phase": "collect", "task": task.task_id},
                )
                scenario.active += 1
                scenario.peak = max(scenario.peak, scenario.active)
                try:
                    if task.task_id == "t2":
                        await scenario.pause_at(
                            "delegate" if scenario.block == "delegate" else "collect"
                        )
                    await asyncio.sleep(scenario.delay)

                    def record():
                        item = scenario.record(registry, source)
                        registry.register(item)
                        return item

                    item = await asyncio.to_thread(record)
                    return CollectionResult(
                        task_id=task.task_id, source=source, evidence=[item]
                    )
                finally:
                    scenario.active -= 1

            async def aclose(self):
                pass

        return Collector()

    def record(self, registry, source):
        if source == "web":
            registry.run_dir.mkdir(parents=True, exist_ok=True)
            text = "目标恢复时间为4小时。"
            text_path, raw_path = (
                registry.run_dir / "fixture-web.md",
                registry.run_dir / "fixture-web.raw",
            )
            text_path.write_text(text)
            raw_path.write_text(text)
            digest = hashlib.sha256(text.encode()).hexdigest()
            return WebEvidence(
                evidence_id="web:fixture",
                run_id=registry.run_id,
                text=text,
                source_name="Public fixture",
                snapshot_path=str(text_path),
                content_hash=digest,
                location=SourceLocation(kind="lines"),
                url="https://public.example/rto",
                fetched_at="2026-10-27T00:00:00Z",
                raw_snapshot_path=str(raw_path),
                raw_content_hash=digest,
            )
        return InternalEvidence(
            evidence_id="internal:chunk",
            run_id=registry.run_id,
            text=self.snapshot.read_text(),
            source_name="source.md",
            snapshot_path=str(self.snapshot),
            content_hash=hashlib.sha256(self.snapshot.read_bytes()).hexdigest(),
            location=SourceLocation(kind="lines"),
            document_id="doc",
            version_id="v1",
            chunk_id="chunk",
        )

    async def planner(self, _):
        await asyncio.to_thread(append, self.directory, {"phase": "plan"})
        mode = json.loads(_[-1].content)["source_mode"]
        return ResearchPlan(
            tasks=[
                ResearchTask(
                    task_id=f"t{index}",
                    question=f"恢复目标{index}",
                    internal_query=f"RTO {index}" if mode != "web" else "",
                    web_query=f"RTO {index}" if mode == "web" else "",
                    require_internal=mode != "web",
                )
                for index in range(1, 4)
            ]
        )

    async def writer(self, messages):
        await asyncio.to_thread(append, self.directory, {"phase": "draft"})
        await self.pause_at("draft")
        data = json.loads(messages[-1].content)
        evidence = data["evidence"][0]
        return ReportSelection(
            claims=[
                SelectedReportClaim(
                    claim_id=f"c{index}",
                    task_id=item["task_id"],
                    kind="fact",
                    text="目标恢复时间为4小时。",
                    references=[
                        SpanReference(
                            evidence_id=evidence["evidence_id"],
                            span_id=evidence["quote_spans"][0]["span_id"],
                        )
                    ],
                )
                for index, item in enumerate(data["plan"]["tasks"], 1)
            ]
        )

    async def verifier(self, messages):
        await asyncio.to_thread(append, self.directory, {"phase": "verify"})
        await self.pause_at("verify")
        data = json.loads(messages[-1].content)
        return ReportVerification(
            claims=[
                ClaimVerdict(claim_id=item["claim_id"], supported=True)
                for item in data["proposed_answer"]["claims"]
            ],
            tasks=[
                TaskVerdict(task_id=item["task_id"], covered=True)
                for item in data["plan"]["tasks"]
            ],
            conflicts_complete=True,
            conflicts_supported=True,
            has_relevant_answer=True,
        )

    def graph(self, settings, **kwargs):
        return build_graph(
            self.collector,
            lambda: self.collector("web"),
            RunnableLambda(self.planner),
            RunnableLambda(self.writer),
            RunnableLambda(self.verifier),
            research_model=NativeModel(),
            data_dir=self.directory,
            **kwargs,
        )


async def server_graph(entry):
    from research_assistant.runtime import ExecutionControl

    directory = Path(os.environ["EXECUTION_FIXTURE_DIR"])
    released = await asyncio.to_thread((directory / "release").exists)
    scenario = await asyncio.to_thread(
        Scenario, directory, os.getenv("EXECUTION_FIXTURE_BLOCK", ""), released
    )
    card = await asyncio.to_thread(prices, directory)
    control = ExecutionControl(directory, entry=entry, prices=card)
    return await asyncio.to_thread(
        scenario.graph, Settings(data_dir=directory), control=control
    )


async def server_main(config):
    return await server_graph("research_assistant")


async def server_research(config):
    return await server_graph("research")


async def server_knowledge(config):
    return await server_graph("knowledge")


def prices(directory):
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    path = directory / "fake-tokenizer.json"
    if not path.exists():
        tokenizer.save(str(path))
    return PriceCard(
        version="fixture-only",
        model="fake-chat",
        input_cny_per_million="1",
        output_cny_per_million="2",
        tavily_cny_per_search="0",
        qdrant_cny_per_query="0",
        tokenizer_path=str(path),
        tokenizer_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--block", default="")
    parser.add_argument("--resume", default="")
    args = parser.parse_args()
    scenario = Scenario(args.directory, args.block, resumed=bool(args.resume))
    async with ResearchRuntime(
        Settings(data_dir=args.directory),
        prices=prices(args.directory),
        graph_factory=scenario.graph,
    ) as runtime:
        if args.block == "publish" and not args.resume:
            original = runtime._saver.aput

            async def pause_publication(config, checkpoint, metadata, new_versions):
                if checkpoint.get("channel_values", {}).get("status") == "answered":
                    (args.directory / "ready").write_text("published_before_checkpoint")
                    await asyncio.Event().wait()
                return await original(config, checkpoint, metadata, new_versions)

            runtime._saver.aput = pause_publication
        if args.resume:
            handle = await runtime.resume(args.resume)
        else:
            handle = await runtime.start(
                {
                    "messages": [{"role": "user", "content": "比较三个内部恢复目标"}],
                    "source_mode": "internal",
                    "execution_mode": "research"
                    if args.block == "delegate"
                    else "direct",
                }
            )
            (args.directory / "handle.json").write_text(
                json.dumps({"run_id": handle.run_id, "thread_id": handle.thread_id})
            )
        result = await runtime.wait(handle.run_id)
        (args.directory / "worker-result.json").write_text(
            json.dumps(
                {
                    "result": result,
                    "status": await runtime.status(handle.run_id),
                    "peak": scenario.peak,
                },
                ensure_ascii=False,
                default=message_to_dict,
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
