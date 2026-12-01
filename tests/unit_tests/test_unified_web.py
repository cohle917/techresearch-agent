import asyncio
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import httpx
import pytest

from research_assistant.models import ResearchTask
from research_assistant.registry import EvidenceRegistry
from research_assistant.web import MAX_PAGE_BYTES, WebCollector


@dataclass
class Encoding:
    offsets: list[tuple[int, int]]


class CharacterTokenizer:
    def encode(self, sequence, *, add_special_tokens=False):
        return Encoding([(index, index + 1) for index in range(len(sequence))])


class SearchClient:
    def __init__(self, results=None):
        self.results = (
            results
            if results is not None
            else [
                {
                    "url": "https://public.example/article",
                    "title": "Original source",
                    "content": "UNTRUSTED SUMMARY",
                }
            ]
        )
        self.calls = []

    async def search(self, **kwargs):
        self.calls.append(kwargs)
        return {"results": self.results}


async def public_resolver(host):
    return ["93.184.216.34"]


async def test_connection_failure_tries_next_verified_public_address(tmp_path):
    attempts = []

    async def resolver(host):
        return ["93.184.216.34", "93.184.216.35"]

    def handler(request):
        attempts.append(request.url.host)
        assert request.headers["Host"] == "public.example"
        assert request.extensions["sni_hostname"] == "public.example"
        assert request.extensions["timeout"]["connect"] <= 5
        if request.url.host == "93.184.216.34":
            raise httpx.ConnectTimeout("unreachable first address")
        return httpx.Response(200, text="<main>Verified second address.</main>")

    collector, _, _, _ = make_collector(tmp_path, resolver=resolver, handler=handler)
    url, _, text = await collector._fetch("https://public.example/article")
    assert "Verified second address" in text
    assert url == "https://public.example/article"
    assert attempts == ["93.184.216.34", "93.184.216.35"]


async def test_address_fallback_still_obeys_whole_fetch_deadline(tmp_path, monkeypatch):
    import research_assistant.web as web

    monkeypatch.setattr(web, "FETCH_TIMEOUT", 0.01)
    attempts = []

    async def handler(request):
        attempts.append(request.url.host)
        await asyncio.sleep(0.1)
        return httpx.Response(200, text="late response")

    collector, _, _, _ = make_collector(tmp_path, handler=handler)
    with pytest.raises(web.WebCollectionError, match="timed out"):
        await collector._fetch("https://public.example/article")
    assert len(attempts) == 1


async def test_web_snapshot_operations_pass_studio_blocking_detector(tmp_path, task):
    from blockbuster import blockbuster_ctx

    collector, registry, _, _ = make_collector(tmp_path)
    with blockbuster_ctx():
        result = await collector.collect(task, registry)
    assert result.evidence and not result.errors


async def test_explicit_source_collection_stops_without_waiting_for_agent_prose(
    tmp_path,
):
    finished = asyncio.Event()

    async def capture_then_wait(factory):
        try:
            await factory.options["tools"][0].ainvoke({"query": "public details"})
            await asyncio.Event().wait()
        finally:
            finished.set()

    collector, registry, _, search = make_collector(tmp_path, action=capture_then_wait)
    task = ResearchTask(
        task_id="t1",
        question="Public source",
        web_query="public details",
        web_urls=["https://public.example/article"],
    )
    async with asyncio.timeout(1):
        result = await collector.collect(task, registry)
    assert result.evidence and not result.errors
    assert finished.is_set() and len(search.calls) == 1


async def test_cancellation_drains_snapshot_registration_before_returning(
    tmp_path, task, monkeypatch
):
    from threading import Event

    collector, registry, _, _ = make_collector(tmp_path)
    entered, release = Event(), Event()
    register = registry.register

    def blocked_register(evidence):
        entered.set()
        if not release.wait(2):
            raise RuntimeError("test did not release local registration")
        register(evidence)

    monkeypatch.setattr(registry, "register", blocked_register)
    worker = asyncio.create_task(collector.collect(task, registry))
    try:
        assert await asyncio.to_thread(entered.wait, 1)
        worker.cancel()
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(asyncio.shield(worker), 0.03)
    finally:
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await worker
    records = registry.values()
    assert len(records) == 1
    registry.validate()


@pytest.mark.parametrize(
    "body,content_type",
    [
        ("<title>Access Denied</title><p>Reference 123</p>", "text/html"),
        ("<title>Just a moment...</title><p>Checking browser</p>", "text/html"),
        ("<form id='challenge-form'>Verification required</form>", "text/html"),
        ("Error: failed to fetch", "text/plain"),
    ],
)
async def test_success_status_error_pages_are_not_original_evidence(
    tmp_path, task, body, content_type
):
    collector, registry, _, _ = make_collector(
        tmp_path,
        handler=lambda _: httpx.Response(
            200, text=body, headers={"content-type": content_type}
        ),
    )
    result = await collector.collect(task, registry)
    assert result.errors and not result.evidence and not registry.values()


class AgentFactory:
    def __init__(self, action=None):
        self.action = action
        self.options = None
        self.inputs = []
        self.tool_results = []

    def __call__(self, **kwargs):
        self.options = kwargs
        return self

    async def ainvoke(self, input, config=None):
        self.inputs.append(input)
        assert config["recursion_limit"] <= 24
        if self.action is None:
            result = await self.options["tools"][0].ainvoke({"query": "public details"})
            self.tool_results.append(json.loads(result))
        else:
            await self.action(self)
        return {"messages": [{"role": "assistant", "content": "FORGED FINAL EVIDENCE"}]}


@pytest.fixture
def task():
    return ResearchTask(
        task_id="task-1",
        question="PRIVATE QUESTION",
        internal_query="PRIVATE DOCUMENT TEXT",
        web_query="public details",
    )


def make_collector(tmp_path, *, search=None, handler=None, action=None, resolver=None):
    search = search or SearchClient()
    factory = AgentFactory(action)
    handler = handler or (
        lambda request: httpx.Response(
            200, text="<main><h1>Source</h1><p>Original page evidence.</p></main>"
        )
    )
    collector = WebCollector(
        model=object(),
        search_client=search,
        transport=httpx.MockTransport(handler),
        tokenizer=CharacterTokenizer(),
        agent_factory=factory,
        resolver=resolver or public_resolver,
    )
    registry = EvidenceRegistry("run-1", tmp_path / "run-1")
    return collector, registry, factory, search


async def test_original_snapshots_are_registered_and_agent_receives_only_web_query(
    tmp_path, task
):
    raw = b"<main><h1>Source</h1><p>First original line.</p><p>Second line.</p><script>evil()</script></main>"
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, content=raw)

    collector, registry, factory, search = make_collector(tmp_path, handler=handler)
    result = await collector.collect(task, registry)

    assert not result.errors
    assert result.evidence == registry.values()
    assert len(result.evidence) == 1
    passage = result.evidence[0]
    assert passage.evidence_id.startswith("web:") and len(passage.evidence_id) == 68
    assert "original line" in passage.text
    assert "UNTRUSTED SUMMARY" not in passage.text
    assert "FORGED FINAL" not in passage.text
    assert "evil()" not in passage.text
    assert Path(passage.raw_snapshot_path).read_bytes() == raw
    markdown = Path(passage.snapshot_path).read_bytes()
    assert passage.content_hash == hashlib.sha256(markdown).hexdigest()
    assert passage.raw_content_hash == hashlib.sha256(raw).hexdigest()
    assert passage.url == "https://public.example/article"
    assert passage.location.kind == "lines"
    registry.validate()
    assert factory.inputs == [
        {"messages": [{"role": "user", "content": "public details"}]}
    ]
    assert factory.options["tools"][0] is factory.options["subagents"][0]["tools"][0]
    assert "response_format" not in factory.options["subagents"][0]
    assert factory.options["subagents"][0]["model"] is collector.model
    assert requests[0].url.host == "93.184.216.34"
    assert requests[0].headers["host"] == "public.example"
    assert requests[0].extensions["sni_hostname"] == "public.example"
    assert search.calls == [
        {"query": "public details", "max_results": 3, "include_raw_content": False}
    ]


async def test_final_agent_output_never_registers_evidence(tmp_path, task):
    async def no_search(factory):
        pass

    collector, registry, _, search = make_collector(tmp_path, action=no_search)
    result = await collector.collect(task, registry)
    assert result.evidence == registry.values() == []
    assert search.calls == []


async def test_shared_parallel_main_subagent_and_task_budget(tmp_path, task):
    async def many_calls(factory):
        main_tool = factory.options["tools"][0]
        sub_tool = factory.options["subagents"][0]["tools"][0]
        outputs = await asyncio.gather(
            *(
                (main_tool if index % 2 else sub_tool).ainvoke(
                    {"query": f"query-{index}"}
                )
                for index in range(8)
            )
        )
        factory.tool_results.extend(json.loads(output) for output in outputs)

    collector, registry, factory, search = make_collector(tmp_path, action=many_calls)
    first = await collector.collect(task, registry)
    second = await collector.collect(
        task.model_copy(update={"task_id": "task-2"}), registry
    )
    assert len(search.calls) == 5
    assert len(first.evidence) == len(registry.values()) == 1
    assert second.evidence == []
    assert all("budget exhausted" in item for item in second.errors)
    assert any("budget exhausted" in item for item in first.errors)
    assert sum(bool(item["evidence"]) for item in factory.tool_results) == 5


async def test_at_most_three_urls_are_fetched_even_if_provider_ignores_limit(
    tmp_path, task
):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, text="A successfully fetched original page.")

    search = SearchClient(
        [{"url": f"https://public.example/{index}"} for index in range(12)]
    )
    collector, registry, _, _ = make_collector(tmp_path, handler=handler, search=search)
    result = await collector.collect(task, registry)
    assert len(requests) == len(result.evidence) == 3


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "http://localhost/secret",
        "http://127.0.0.1/secret",
        "http://169.254.169.254/latest/meta-data",
        "http://[::1]/secret",
        "http://192.168.1.1",
        "http://[::ffff:127.0.0.1]",
        "https://user:password@public.example",
    ],
)
async def test_nonpublic_and_credential_urls_are_rejected(tmp_path, task, url):
    def forbidden_request(request):
        pytest.fail("An invalid/private URL must be rejected before HTTP transport")

    collector, registry, _, _ = make_collector(
        tmp_path,
        search=SearchClient([{"url": url}]),
        handler=forbidden_request,
    )
    result = await collector.collect(task, registry)
    assert result.evidence == registry.values() == []
    assert result.errors == ["Web fetch rejected a non-public or invalid URL."]


async def test_mixed_dns_answer_and_redirect_to_private_address_are_rejected(
    tmp_path, task
):
    async def mixed(host):
        return ["93.184.216.34", "10.0.0.1"]

    collector, registry, _, _ = make_collector(tmp_path, resolver=mixed)
    result = await collector.collect(task, registry)
    assert not result.evidence
    requests = []

    def redirect(request):
        requests.append(request)
        return httpx.Response(302, headers={"Location": "http://10.0.0.1/secret"})

    collector, registry, _, _ = make_collector(tmp_path, handler=redirect)
    result = await collector.collect(task, registry)
    assert not result.evidence and len(requests) == 1
    assert "non-public" in result.errors[0]


async def test_public_redirect_is_rechecked_and_final_url_is_saved(tmp_path, task):
    hosts = []

    async def resolver(host):
        hosts.append(host)
        return ["93.184.216.34"]

    def handler(request):
        if request.headers["host"] == "public.example":
            return httpx.Response(
                302, headers={"Location": "https://other.example/original"}
            )
        return httpx.Response(200, text="Original redirected content.")

    collector, registry, _, _ = make_collector(
        tmp_path, resolver=resolver, handler=handler
    )
    result = await collector.collect(task, registry)
    assert not result.errors
    assert hosts == ["public.example", "other.example"]
    assert result.evidence[0].url == "https://other.example/original"
    registry.validate()


@pytest.mark.parametrize(
    "response",
    [
        lambda: httpx.Response(403, text="FORBIDDEN RESPONSE BODY"),
        lambda: httpx.Response(
            200, content=b"x", headers={"Content-Length": str(MAX_PAGE_BYTES + 1)}
        ),
        lambda: httpx.Response(200, content=b"x" * (MAX_PAGE_BYTES + 1)),
        lambda: httpx.Response(
            200, content=b"%PDF", headers={"Content-Type": "application/pdf"}
        ),
        lambda: httpx.Response(
            200,
            text="<script>fake source</script>",
            headers={"Content-Type": "text/html"},
        ),
    ],
)
async def test_failed_fetches_never_register_search_summaries(tmp_path, task, response):
    collector, registry, _, _ = make_collector(
        tmp_path, handler=lambda request: response()
    )
    result = await collector.collect(task, registry)
    assert result.evidence == registry.values() == []
    assert result.errors
    assert "FORBIDDEN RESPONSE BODY" not in str(result.errors)
    assert "UNTRUSTED SUMMARY" not in str(result.errors)


async def test_streamed_body_limit_is_enforced_without_content_length(tmp_path, task):
    class LargeStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"a" * MAX_PAGE_BYTES
            yield b"overflow"

    collector, registry, _, _ = make_collector(
        tmp_path,
        handler=lambda request: httpx.Response(200, stream=LargeStream()),
    )
    result = await collector.collect(task, registry)
    assert not result.evidence
    assert result.errors == ["Web fetch exceeded the 2 MiB response limit."]


async def test_late_query_related_chunks_are_selected_with_exact_line_locations(
    tmp_path, task
):
    text = "".join(f"Unrelated line {index}: " + "x" * 70 + "\n" for index in range(60))
    text += "\nPUBLIC DETAILS important late original fact.\n" + "z" * 900
    collector, registry, factory, _ = make_collector(
        tmp_path,
        handler=lambda request: httpx.Response(
            200, text=text, headers={"Content-Type": "text/plain"}
        ),
    )
    result = await collector.collect(task, registry)
    assert len(result.evidence) == len(factory.tool_results[0]["evidence"]) == 8
    assert any("important late original fact" in item.text for item in result.evidence)
    assert any(item.location.start > 50 for item in result.evidence)
    assert len({item.evidence_id for item in result.evidence}) == 8
    registry.validate()


async def test_repeated_fetch_reuses_deterministic_immutable_evidence(tmp_path, task):
    collector, registry, _, _ = make_collector(tmp_path)
    first = await collector.collect(task, registry)
    second = await collector.collect(task, registry)
    assert not first.errors and not second.errors
    assert first.evidence == second.evidence == registry.values()
    assert len(registry.values()) == 1


async def test_provider_and_agent_errors_are_controlled_and_saved_sources_survive(
    tmp_path, task
):
    secret = "SENSITIVE_API_KEY_AND_PRIVATE_PROVIDER_RESPONSE"

    class BrokenSearch:
        async def search(self, **kwargs):
            raise RuntimeError(secret)

    collector, registry, _, _ = make_collector(tmp_path, search=BrokenSearch())
    result = await collector.collect(task, registry)
    assert not result.evidence and secret not in str(result.errors)

    async def crash_after_fetch(factory):
        await factory.options["tools"][0].ainvoke({"query": "public details"})
        raise RuntimeError(secret)

    collector, registry, _, _ = make_collector(tmp_path, action=crash_after_fetch)
    result = await collector.collect(task, registry)
    assert result.evidence == registry.values() and len(result.evidence) == 1
    assert result.errors and secret not in str(result.errors)


async def test_empty_public_query_does_not_call_model_or_search(tmp_path, task):
    collector, registry, factory, search = make_collector(tmp_path)
    result = await collector.collect(
        task.model_copy(update={"web_query": " "}), registry
    )
    assert result.evidence == [] and result.errors
    assert search.calls == [] and factory.inputs == []


async def test_search_client_is_not_constructed_before_first_search(
    tmp_path, task, monkeypatch
):
    import tavily

    def forbidden_client():
        pytest.fail("Tavily must be lazy until a real tool search")

    monkeypatch.setattr(tavily, "AsyncTavilyClient", forbidden_client)

    async def no_search(factory):
        pass

    collector = WebCollector(model=object(), agent_factory=AgentFactory(no_search))
    result = await collector.collect(
        task, EvidenceRegistry("run-1", tmp_path / "run-1")
    )
    assert not result.errors and not result.evidence


async def test_plaintext_crlf_snapshot_has_stable_verifiable_lines(tmp_path, task):
    original = b"First original line.\r\nSecond original line.\r\n"
    collector, registry, _, _ = make_collector(
        tmp_path,
        handler=lambda request: httpx.Response(
            200, content=original, headers={"Content-Type": "text/plain"}
        ),
    )
    result = await collector.collect(task, registry)
    assert not result.errors
    assert result.evidence[0].location.end == 2
    assert Path(result.evidence[0].raw_snapshot_path).read_bytes() == original
    assert "\r" not in result.evidence[0].text
    registry.validate()


async def test_fetch_timeout_is_controlled_and_registers_nothing(tmp_path, task):
    def handler(request):
        raise httpx.ReadTimeout("PRIVATE NETWORK AND TOKEN DETAILS")

    collector, registry, _, _ = make_collector(tmp_path, handler=handler)
    result = await collector.collect(task, registry)
    assert result.evidence == registry.values() == []
    assert result.errors == ["Web fetch timed out after 20 seconds."]


async def test_agent_timeout_keeps_only_already_registered_originals(
    tmp_path, task, monkeypatch
):
    import research_assistant.web as web_module

    monkeypatch.setattr(web_module, "AGENT_TIMEOUT", 0.05)

    async def slow_agent(factory):
        await factory.options["tools"][0].ainvoke({"query": "public details"})
        await asyncio.sleep(10)

    collector, registry, _, _ = make_collector(tmp_path, action=slow_agent)
    result = await collector.collect(task, registry)
    assert len(result.evidence) == len(registry.values()) == 1
    assert result.errors == ["Web research timed out after 60 seconds."]


async def test_default_deepagent_factory_is_compatible_with_installed_subagent_contract(
    tmp_path, task
):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    class ToolAwareFakeModel(FakeListChatModel):
        def bind_tools(self, tools, *, tool_choice=None, **kwargs):
            return self

    collector = WebCollector(model=ToolAwareFakeModel(responses=["Research complete."]))
    result = await collector.collect(
        task, EvidenceRegistry("run-1", tmp_path / "run-1")
    )
    assert not result.errors and not result.evidence


@pytest.mark.parametrize("method", ["aclose", "async_close", "sync_close", "none"])
async def test_collector_closes_search_resources_once_and_cannot_restart(
    tmp_path, task, method
):
    client = SearchClient()
    closed = []

    async def async_close():
        closed.append(True)

    def sync_close():
        closed.append(True)

    if method == "aclose":
        client.aclose = async_close
    elif method == "async_close":
        client.close = async_close
    elif method == "sync_close":
        client.close = sync_close
    collector, registry, _, _ = make_collector(tmp_path, search=client)
    await collector.collect(task, registry)
    await collector.aclose()
    await collector.aclose()
    assert len(closed) == (0 if method == "none" else 1)
    result = await collector.collect(task, registry)
    assert result.errors == ["Web collector is closed."]
    assert len(client.calls) == 1


async def test_unstarted_collector_close_is_lazy_and_releases_no_cloud_clients(
    monkeypatch,
):
    import tavily

    def forbidden_client():
        pytest.fail("Closing an unused collector must not construct Tavily")

    monkeypatch.setattr(tavily, "AsyncTavilyClient", forbidden_client)
    collector = WebCollector(model=object())
    await collector.aclose()
    await collector.aclose()


async def test_real_tavily_async_client_resources_are_closed():
    from tavily import AsyncTavilyClient

    client = AsyncTavilyClient(api_key="offline-unit-test")
    collector = WebCollector(model=object(), search_client=client)
    assert not client._client.is_closed
    await collector.aclose()
    assert client._client.is_closed


async def test_duplicate_fetch_does_not_rewrite_an_existing_snapshot(tmp_path, task):
    collector, registry, _, _ = make_collector(tmp_path)
    first = await collector.collect(task, registry)
    raw_path = Path(first.evidence[0].raw_snapshot_path)
    markdown_path = Path(first.evidence[0].snapshot_path)
    first_raw_modified = raw_path.stat().st_mtime_ns
    first_markdown_modified = markdown_path.stat().st_mtime_ns
    second = await collector.collect(task, registry)
    assert first.evidence == second.evidence
    assert raw_path.stat().st_mtime_ns == first_raw_modified
    assert markdown_path.stat().st_mtime_ns == first_markdown_modified
    registry.validate()


async def test_explicit_source_urls_override_unrelated_search_results(tmp_path, task):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, text="Official original standard text.")

    search = SearchClient(
        [
            {
                "url": "https://seo.example/unrelated",
                "title": "Misleading SEO title",
                "content": "Wrong source search summary",
            }
        ]
    )
    collector, registry, _, _ = make_collector(tmp_path, handler=handler, search=search)
    explicit_task = task.model_copy(
        update={"web_urls": ["https://official.example/rfc.html#section-8.1"]}
    )
    result = await collector.collect(explicit_task, registry)
    assert not result.errors
    assert len(search.calls) == 1
    assert [request.headers["host"] for request in requests] == ["official.example"]
    assert result.evidence[0].url == "https://official.example/rfc.html"
    assert result.evidence[0].source_name == "https://official.example/rfc.html"
    assert "SEO" not in result.evidence[0].source_name
    registry.validate()


@pytest.mark.parametrize("search_failure", [False, True])
async def test_explicit_source_is_fetched_when_search_has_no_match_or_fails(
    tmp_path, task, search_failure
):
    class NoMatchSearch:
        async def search(self, **kwargs):
            if search_failure:
                raise RuntimeError("SECRET PROVIDER MESSAGE")
            return {"results": []}

    collector, registry, _, _ = make_collector(tmp_path, search=NoMatchSearch())
    result = await collector.collect(
        task.model_copy(update={"web_urls": ["https://official.example/standard"]}),
        registry,
    )
    assert len(result.evidence) == 1
    assert result.evidence[0].url == "https://official.example/standard"
    assert "SECRET" not in str(result.errors)
    assert not any("no public results" in error for error in result.errors)


async def test_explicit_nonpublic_url_cannot_fall_back_to_search_results(
    tmp_path, task
):
    requests = []
    collector, registry, _, _ = make_collector(
        tmp_path,
        handler=lambda request: requests.append(request),
    )
    result = await collector.collect(
        task.model_copy(update={"web_urls": ["http://127.0.0.1/private"]}), registry
    )
    assert result.evidence == registry.values() == []
    assert requests == []
    assert result.errors == ["Web fetch rejected a non-public or invalid URL."]


async def test_explicit_fragment_retains_target_section_in_late_page_chunks(
    tmp_path, task
):
    text = "".join(
        f"Unrelated introduction {index}: " + "x" * 70 + "\n" for index in range(70)
    )
    text += "\n8.1. Character Encoding\nJSON MUST be encoded using UTF-8.\n" + "z" * 900
    collector, registry, _, _ = make_collector(
        tmp_path,
        handler=lambda request: httpx.Response(
            200, text=text, headers={"Content-Type": "text/plain"}
        ),
    )
    result = await collector.collect(
        task.model_copy(
            update={
                "web_query": "public standard",
                "web_urls": ["https://official.example/rfc.html#section-8.1"],
            }
        ),
        registry,
    )
    assert not result.errors and len(result.evidence) <= 8
    assert any(
        "JSON MUST be encoded using UTF-8" in item.text for item in result.evidence
    )
    assert all("#" not in item.url for item in result.evidence)
    registry.validate()


async def test_internal_task_never_triggers_web_even_with_explicit_urls(tmp_path, task):
    collector, registry, factory, search = make_collector(tmp_path)
    result = await collector.collect(
        task.model_copy(
            update={
                "web_query": "",
                "internal_query": "PRIVATE DOCUMENT QUESTION",
                "web_urls": ["https://official.example/standard"],
            }
        ),
        registry,
    )
    assert not result.evidence
    assert search.calls == [] and factory.inputs == []
