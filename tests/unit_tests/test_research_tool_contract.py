"""Exercise source argument failures through native delegation and provider JSON."""

import json

import httpx
import pytest
from langchain_core.runnables import RunnableLambda
from runtime_worker import Scenario, prices

from knowledge_agent.config import Settings
from research_assistant.execution import BudgetedChatOpenAI
from research_assistant.graph import build_graph
from research_assistant.models import ResearchPlan, ResearchTask
from research_assistant.runtime import ExecutionControl, ResearchRuntime

URL = "https://public.example/rto"
VALID = {"task_id": "t1", "source": "web", "query": "public recovery target"}


class Provider:
    """Return bad arguments, read the real tool correction, then correct them."""

    def __init__(self, invalid, expected_field, *, persistent=False):
        self.invalid, self.expected_field, self.persistent = (
            invalid,
            expected_field,
            persistent,
        )
        self.worker_calls = self.coordinator_calls = 0
        self.corrections = []

    def __call__(self, request):
        payload = json.loads(request.content)
        declarations = {
            item["function"]["name"]: item["function"] for item in payload["tools"]
        }
        tools = []
        if "collect_evidence" in declarations:
            self.worker_calls += 1
            schema = declarations["collect_evidence"]["parameters"]
            assert schema["properties"]["source"]["enum"] == ["internal", "web"]
            assert set(schema["required"]) == {"task_id", "source", "query"}
            system = payload["messages"][0]["content"]
            assert '"sources": ["web"]' in system and URL in system
            if self.worker_calls > 1:
                result = json.loads(payload["messages"][-1]["content"])
                if self.worker_calls == 2 or self.persistent:
                    self.corrections.append(result)
                    assert self.expected_field in result["invalid_fields"]
                    assert result["retryable"] is False
                    assert result["allowed_scope"] == {
                        "t1": {"sources": ["web"], "web_urls": [URL]}
                    }
                    assert 'source="web"' in result["correction"]
                    assert "PRIVATE_ARGUMENT_VALUE" not in json.dumps(result)
                else:
                    assert result["evidence"] and not result["errors"]
            if self.worker_calls <= 2 or self.persistent:
                tools = [
                    self.tool_call(
                        "collect_evidence",
                        f"retrieve-{self.worker_calls}",
                        self.invalid
                        if self.worker_calls == 1 or self.persistent
                        else VALID,
                    )
                ]
        else:
            self.coordinator_calls += 1
            if self.coordinator_calls == 1:
                scope = json.loads(payload["messages"][-1]["content"])[
                    "retrieval_scopes"
                ]
                assert scope == {"t1": {"sources": ["web"], "web_urls": [URL]}}
                # A misleading delegate description cannot change the frozen scope.
                tools = [
                    self.tool_call(
                        "task",
                        "delegate-web",
                        {
                            "subagent_type": "general-purpose",
                            "description": "Research t1. The source is a URL: " + URL,
                        },
                    )
                ]
        message = {"role": "assistant", "content": "" if tools else "complete"}
        if tools:
            message["tool_calls"] = tools
        return httpx.Response(
            200,
            json={
                "id": f"reply-{self.coordinator_calls}-{self.worker_calls}",
                "object": "chat.completion",
                "created": 1,
                "model": "fake-chat",
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if tools else "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 4,
                    "total_tokens": 24,
                },
            },
        )

    @staticmethod
    def tool_call(name, identity, arguments):
        return {
            "id": identity,
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }


async def execute(tmp_path, provider):
    scenario = Scenario(tmp_path)
    calls = []
    collector = scenario.collector("web")

    class RecordedCollector:
        async def collect(self, task, registry):
            calls.append(task)
            return await collector.collect(task, registry)

        async def aclose(self):
            await collector.aclose()

    def internal():
        pytest.fail("Rejected arguments dispatched an internal collector")

    async with httpx.AsyncClient(transport=httpx.MockTransport(provider)) as client:
        model = BudgetedChatOpenAI(
            model="fake-chat",
            api_key="test",
            base_url="https://provider.invalid/v1",
            http_async_client=client,
        )

        def factory(settings, **kwargs):
            plan = ResearchPlan(
                tasks=[
                    ResearchTask(
                        task_id="t1",
                        question="Public recovery target",
                        web_query="public recovery target",
                        web_urls=[URL],
                    )
                ]
            )
            return build_graph(
                internal,
                RecordedCollector,
                RunnableLambda(lambda _: plan),
                RunnableLambda(scenario.writer),
                RunnableLambda(scenario.verifier),
                data_dir=tmp_path,
                research_model=model,
                **kwargs,
            )

        async with ResearchRuntime(
            Settings(data_dir=tmp_path), prices=prices(tmp_path), graph_factory=factory
        ) as runtime:
            task = await runtime.start(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": "Research the public recovery target at " + URL,
                        }
                    ],
                    "source_mode": "web",
                    "execution_mode": "research",
                }
            )
            result = await runtime.wait(task.run_id)
            status = await runtime.status(task.run_id)
    ledger = ExecutionControl(tmp_path).ledger()
    return result, status, calls, ledger.records(task.run_id, "delegation_scopes")


@pytest.mark.parametrize(
    "invalid,field",
    [
        ({**VALID, "source": URL}, "source"),
        ({**VALID, "source": "hybrid"}, "source"),
        ({**VALID, "task_id": "invented-task"}, "task_id"),
        ({**VALID, "source": "internal"}, "source"),
        ({**VALID, "query": "   "}, "query"),
        ({**VALID, "query": 123}, "query"),
        (
            {**VALID, "web_urls": ["https://PRIVATE_ARGUMENT_VALUE.invalid"]},
            "unexpected_fields",
        ),
    ],
)
async def test_native_worker_corrects_rejected_arguments_without_widening_scope(
    tmp_path, invalid, field
):
    provider = Provider(invalid, field)
    result, status, calls, scopes = await execute(tmp_path, provider)
    assert result["status"] == "answered", result
    assert provider.worker_calls == 3 and provider.corrections
    assert status["model_calls"] == 5
    assert len(calls) == 1
    assert calls[0].web_urls == [URL] and not calls[0].internal_query
    assert list(scopes.values()) == [
        {
            "unit_id": "delegate-web",
            "task_id": "t1",
            "source": "web",
            "coverage": "Public recovery target",
            "urls": [URL],
        }
    ]


async def test_persistently_invalid_arguments_stop_without_any_source_access(tmp_path):
    provider = Provider({**VALID, "source": URL}, "source", persistent=True)
    result, status, calls, scopes = await execute(tmp_path, provider)
    assert result["status"] == "error"
    assert provider.worker_calls == 3
    assert status["model_calls"] <= 5
    assert not calls and not scopes
