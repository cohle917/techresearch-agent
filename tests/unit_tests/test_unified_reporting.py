"""Exercise planning, provenance, semantic auditing, and deterministic rendering."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import var_child_runnable_config
from langsmith import get_tracing_context, tracing_context

from knowledge_agent.config import ConfigurationError, Settings
from knowledge_agent.models import SourceLocation
from knowledge_agent.quotations import (
    CitationSelectionError,
    QuoteCatalog,
    QuoteSource,
    SpanReference,
)
from research_assistant import reporting
from research_assistant.models import (
    ClaimVerdict,
    CollectionResult,
    InternalEvidence,
    Reference,
    ReportClaim,
    ReportConflict,
    ReportDraft,
    ReportSelection,
    ReportVerification,
    ResearchPlan,
    ResearchTask,
    SelectedReportClaim,
    TaskVerdict,
    WebEvidence,
)


class FakeModel:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[list[BaseMessage]] = []
        self.configs: list[RunnableConfig | None] = []
        self.contexts: list[dict[str, object]] = []
        self.inherited: list[RunnableConfig | None] = []

    async def ainvoke(
        self, input: list[BaseMessage], config: RunnableConfig | None = None
    ) -> object:
        self.calls.append(input)
        self.configs.append(config)
        self.contexts.append(get_tracing_context())
        self.inherited.append(var_child_runnable_config.get())
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.mark.parametrize(
    "source",
    [
        "Policy limit:    12 requests.",
        "[Encrypt all backup data](https://example.org/encrypt) at rest and in transit.",
        "| **Test restores** | Verify monthly | All tiers |",
        "中文（例外）：紧急申请另行处理。",
        "Preserve non-breaking\u00a0space and `code`.",
        "Do not combine First. OMITTED Second.",
    ],
)
async def test_selected_span_is_extracted_verbatim_without_model_copying(
    internal, source
):
    evidence = internal.model_copy(update={"text": source})
    proposed = select_claim(evidence)
    draft = await reporting.generate_draft(
        FakeModel(proposed), "Policy?", make_plan(), [evidence], []
    )
    assert reporting.citation_errors(make_plan(), draft, [evidence]) == []
    assert draft.claims[0].references[0].quote == source
    assert "quote" not in proposed.model_dump_json()


def select_claim(item, *, span_index=0):
    catalog = QuoteCatalog([QuoteSource(item.evidence_id, item.run_id, item.text)])
    return ReportSelection(
        claims=[
            SelectedReportClaim(
                claim_id="c1",
                task_id="t1",
                kind="fact",
                text="审批需要五天。",
                references=[
                    SpanReference(
                        evidence_id=item.evidence_id,
                        span_id=catalog.payload(item.evidence_id)[span_index][
                            "span_id"
                        ],
                    )
                ],
            )
        ]
    )


async def test_only_the_selected_occurrence_is_extracted(internal):
    evidence = internal.model_copy(
        update={"text": "第一段：12 requests.\n第二段：21 requests."}
    )
    draft = await reporting.generate_draft(
        FakeModel(select_claim(evidence, span_index=1)),
        "Policy?",
        make_plan(),
        [evidence],
        [],
    )
    assert draft.claims[0].references[0].quote == "第二段：21 requests."


@pytest.mark.parametrize("mutation", ["invented", "other-source", "previous-run"])
async def test_draft_rejects_unadvertised_span_ids(internal, mutation):
    proposal = select_claim(internal)
    if mutation == "invented":
        proposal.claims[0].references[0].span_id = "fabricated"
    elif mutation == "other-source":
        proposal.claims[0].references[0].evidence_id = "other"
    else:
        internal = internal.model_copy(update={"run_id": "next-run"})
    with pytest.raises(CitationSelectionError):
        await reporting.generate_draft(
            FakeModel(proposal), "?", make_plan(), [internal], []
        )


async def test_model_authored_quotes_are_not_accepted_as_selections(internal):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        await reporting.generate_draft(
            FakeModel(ReportDraft(claims=[make_claim(internal)]).model_dump()),
            "?",
            make_plan(),
            [internal],
            [],
        )


@pytest.fixture
def internal(tmp_path: Path) -> InternalEvidence:
    return InternalEvidence(
        evidence_id="i1",
        run_id="run-1",
        text="审批需要五天。适用于一般申请，紧急申请另行处理。",
        source_name="政策 [正式版].md",
        snapshot_path=str(tmp_path / "政策 [正式版].md"),
        content_hash="internal-hash",
        location=SourceLocation(kind="lines", start=3, end=4),
        document_id="policy",
        version_id="v2",
        chunk_id="chunk-1",
    )


@pytest.fixture
def web(tmp_path: Path) -> WebEvidence:
    return WebEvidence(
        evidence_id="w1",
        run_id="run-1",
        text="行业通常需要三天。该统计为一般性参考，不代表各公司规定。",
        source_name="行业报告",
        snapshot_path=str(tmp_path / "web.txt"),
        content_hash="web-hash",
        location=SourceLocation(kind="lines", start=1, end=1),
        url="https://example.org/report?q=(approval)",
        fetched_at="2026-10-26T00:00:00Z",
        raw_snapshot_path=str(tmp_path / "web.html"),
        raw_content_hash="raw-hash",
    )


def make_plan(*, two_tasks: bool = False, layout: str = "short") -> ResearchPlan:
    tasks = [
        ResearchTask(
            task_id="t1",
            question="内部需要几天？",
            internal_query="审批",
            require_internal=True,
        )
    ]
    if two_tasks:
        tasks.append(
            ResearchTask(task_id="t2", question="行业通常几天？", web_query="行业 审批")
        )
    return ResearchPlan(layout=layout, tasks=tasks)


def make_claim(
    item: InternalEvidence | WebEvidence,
    *,
    claim_id: str = "c1",
    task_id: str = "t1",
    kind: str = "fact",
    quote: str | None = None,
) -> ReportClaim:
    excerpt = quote or item.text.split("。")[0] + "。"
    return ReportClaim(
        claim_id=claim_id,
        task_id=task_id,
        kind=kind,
        text=excerpt,
        references=[Reference(evidence_id=item.evidence_id, quote=excerpt)],
    )


def make_verification(
    draft: ReportDraft,
    plan: ResearchPlan,
    *,
    uncovered: set[str] | None = None,
    has_relevant_answer: bool | None = None,
) -> ReportVerification:
    return ReportVerification(
        claims=[
            ClaimVerdict(claim_id=claim.claim_id, supported=True)
            for claim in draft.claims
        ],
        tasks=[
            TaskVerdict(
                task_id=task.task_id, covered=task.task_id not in (uncovered or set())
            )
            for task in plan.tasks
        ],
        conflicts_complete=True,
        conflicts_supported=True,
        has_relevant_answer=bool(draft.claims)
        if has_relevant_answer is None
        else has_relevant_answer,
    )


def test_factory_uses_existing_deepseek_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    factory = Mock()
    monkeypatch.setattr(reporting, "ChatOpenAI", factory)
    with pytest.raises(ConfigurationError):
        reporting.create_models(Settings())
    factory.assert_not_called()
    models = reporting.create_models(Settings(deepseek_api_key="test-key"))
    assert len(models) == 3
    options = dict(factory.call_args.kwargs)
    timeout = options.pop("timeout")
    assert timeout.connect <= 10 and timeout.read <= 60
    assert options == {
        "model": "deepseek-flash",
        "api_key": "test-key",
        "base_url": "https://api.deepseek.com",
        "temperature": 0.0,
        "max_retries": 1,
        "use_responses_api": False,
        "extra_body": {"thinking": {"type": "disabled"}},
    }
    assert [
        call.args[0]
        for call in factory.return_value.with_structured_output.call_args_list
    ] == [ResearchPlan, ReportSelection, ReportVerification]
    assert [
        call.kwargs
        for call in factory.return_value.with_structured_output.call_args_list
    ] == [
        {"method": "json_mode", "include_raw": True},
        {"method": "json_mode", "include_raw": True},
        {"method": "json_mode", "include_raw": True},
    ]


@pytest.mark.parametrize("source_mode", ["internal", "web", "hybrid"])
async def test_planner_replaces_ids_and_enforces_source_mode(source_mode: str) -> None:
    proposal = ResearchPlan(
        tasks=[
            ResearchTask(
                task_id="invented",
                question="需要几天？",
                internal_query="内部审批",
                web_query="approval timelines",
                web_urls=["https://model-invented.example/unsupported"],
                require_internal=True,
            )
        ]
    )
    model = FakeModel(proposal.model_dump())
    plan = await reporting.plan_question(model, "内部审批与行业实践比较", source_mode)
    assert [task.task_id for task in plan.tasks] == [
        f"t{i}" for i in range(1, len(plan.tasks) + 1)
    ]
    if source_mode == "internal":
        assert plan.tasks[0].require_internal and not plan.tasks[0].web_query
    elif source_mode == "web":
        assert not plan.tasks[0].require_internal and not plan.tasks[0].internal_query
    else:
        assert len(plan.tasks) == 2
        assert plan.tasks[0].internal_query and not plan.tasks[0].web_query
        assert plan.tasks[1].web_query and not plan.tasks[1].internal_query
    assert all(not task.web_urls for task in plan.tasks)
    payload = json.loads(str(model.calls[0][1].content))
    assert set(payload) == {"question", "source_mode"}


async def test_empty_public_query_does_not_copy_private_question() -> None:
    model = FakeModel(
        ResearchPlan(tasks=[ResearchTask(task_id="x", question="密钥 secret")])
    )
    plan = await reporting.plan_question(model, "密钥 secret", "web")
    assert plan.tasks[0].web_query == ""


@pytest.mark.parametrize("source_mode", ["internal", "web", "hybrid"])
async def test_explicit_web_urls_come_only_from_original_question(
    source_mode: str,
) -> None:
    model = FakeModel(
        ResearchPlan(
            tasks=[
                ResearchTask(
                    task_id="model-id",
                    question="比较编码要求",
                    internal_query="内部编码",
                    web_query="RFC encoding",
                    require_internal=True,
                    web_urls=["https://model-invented.example/unsupported"],
                )
            ]
        )
    )
    question = (
        "比较内部政策与 https://official.example/rfc.html，"
        "另见 <https://official.example/other>。重复 https://official.example/rfc.html）。"
    )
    plan = await reporting.plan_question(model, question, source_mode)
    for task in plan.tasks:
        assert task.web_urls == (
            ["https://official.example/rfc.html", "https://official.example/other"]
            if task.web_query
            else []
        )


async def test_hybrid_rejects_excess_tasks_instead_of_losing_queries() -> None:
    model = FakeModel(
        ResearchPlan(
            tasks=[
                ResearchTask(
                    task_id=str(i),
                    question="比较",
                    internal_query="内部",
                    web_query="public",
                )
                for i in range(2)
            ]
        )
    )
    with pytest.raises(ValueError, match="too_many_source_scoped_tasks"):
        await reporting.plan_question(model, "比较", "hybrid")


async def test_draft_receives_original_context_and_repair_feedback(
    internal: InternalEvidence,
) -> None:
    plan = make_plan()
    draft = ReportDraft(claims=[make_claim(internal)])
    model = FakeModel(select_claim(internal).model_dump())
    collection = CollectionResult(
        task_id="t1",
        source="internal",
        evidence=[internal],
        errors=["safe_collection_error"],
    )
    result = await reporting.generate_draft(
        model,
        "多久？",
        plan,
        [internal],
        [collection],
        draft=draft,
        feedback=["claim_not_supported"],
    )
    assert result.claims[0].text == draft.claims[0].text
    assert result.claims[0].references[0].quote == internal.text
    payload = json.loads(str(model.calls[0][1].content))
    assert payload["evidence"][0]["text"] == internal.text
    assert payload["previous_draft"] == draft.model_dump()
    assert payload["validation_failures"] == ["claim_not_supported"]
    assert payload["collections"][0]["collection_failed"] is True


@pytest.mark.parametrize(
    "mutation",
    [
        "unknown_evidence",
        "not_exact",
        "whitespace",
        "unknown_task",
        "duplicate_claim",
        "mixed_run",
        "duplicate_evidence",
    ],
)
def test_program_validation_rejects_forged_or_ambiguous_provenance(
    internal: InternalEvidence, mutation: str
) -> None:
    claim = make_claim(internal)
    evidence = [internal]
    draft = ReportDraft(claims=[claim])
    if mutation == "unknown_evidence":
        claim.references[0].evidence_id = "previous-run-id"
    elif mutation == "not_exact":
        claim.references[0].quote = "审批需要两天。"
    elif mutation == "whitespace":
        claim.references[0].quote = " "
    elif mutation == "unknown_task":
        claim.task_id = "foreign-task"
    elif mutation == "duplicate_claim":
        draft.claims.append(claim.model_copy())
    elif mutation == "mixed_run":
        evidence.append(
            internal.model_copy(update={"evidence_id": "other", "run_id": "old-run"})
        )
    else:
        evidence.append(internal)
    assert reporting.citation_errors(make_plan(), draft, evidence)


def test_internal_facts_require_internal_source_but_analysis_can_compare(
    web: WebEvidence,
) -> None:
    plan = make_plan()
    draft = ReportDraft(claims=[make_claim(web)])
    assert "internal_fact_requires_internal_evidence" in reporting.citation_errors(
        plan, draft, [web]
    )
    draft.claims[0].kind = "analysis"
    assert reporting.citation_errors(plan, draft, [web]) == []


def test_conflicts_need_real_claims_and_distinct_sources(
    internal: InternalEvidence, web: WebEvidence
) -> None:
    plan = make_plan(two_tasks=True)
    claims = [make_claim(internal), make_claim(web, claim_id="c2", task_id="t2")]
    draft = ReportDraft(
        claims=claims,
        conflicts=[ReportConflict(claim_ids=["c1", "missing"], explanation="不同")],
    )
    assert "invalid_conflict_claims" in reporting.citation_errors(
        plan, draft, [internal, web]
    )
    draft.conflicts[0].claim_ids = ["c1", "c2"]
    assert reporting.citation_errors(plan, draft, [internal, web]) == []
    other_chunk = internal.model_copy(
        update={"evidence_id": "i2", "chunk_id": "chunk-2"}
    )
    draft.claims[1] = make_claim(other_chunk, claim_id="c2", task_id="t2")
    assert "conflict_requires_distinct_sources" in reporting.citation_errors(
        plan, draft, [internal, other_chunk]
    )


async def test_semantic_audit_sees_uncited_evidence_and_full_quote_context(
    internal: InternalEvidence, web: WebEvidence
) -> None:
    plan = make_plan(two_tasks=True)
    draft = ReportDraft(claims=[make_claim(internal)])
    report = make_verification(draft, plan, uncovered={"t2"})
    model = FakeModel(report)
    errors, result = await reporting.validate_draft(
        model, "比较", plan, draft, [internal, web]
    )
    assert errors == [] and result == report
    payload = json.loads(str(model.calls[0][1].content))
    assert [item["text"] for item in payload["evidence"]] == [internal.text, web.text]


@pytest.mark.parametrize(
    "problem",
    [
        "claim_missing",
        "claim_duplicate",
        "claim_extra",
        "task_missing",
        "task_duplicate",
        "task_extra",
        "unsupported",
        "omitted_conflict",
        "covered_without_claims",
    ],
)
async def test_semantic_verdicts_must_completely_and_uniquely_audit_report(
    internal: InternalEvidence, problem: str
) -> None:
    plan = make_plan(two_tasks=True)
    draft = ReportDraft(claims=[make_claim(internal)])
    report = make_verification(draft, plan, uncovered={"t2"})
    if problem == "claim_missing":
        report.claims.clear()
    elif problem == "claim_duplicate":
        report.claims.append(report.claims[0])
    elif problem == "claim_extra":
        report.claims.append(ClaimVerdict(claim_id="extra", supported=True))
    elif problem == "task_missing":
        report.tasks.pop()
    elif problem == "task_duplicate":
        report.tasks.append(report.tasks[0])
    elif problem == "task_extra":
        report.tasks.append(TaskVerdict(task_id="extra", covered=False))
    elif problem == "unsupported":
        report.claims[0].supported = False
    elif problem == "omitted_conflict":
        report.conflicts_complete = False
    else:
        report.tasks[1].covered = True
    errors, result = await reporting.validate_draft(
        FakeModel(report), "比较", plan, draft, [internal]
    )
    assert errors and result is report


async def test_invalid_citations_skip_semantic_call(internal: InternalEvidence) -> None:
    claim = make_claim(internal)
    claim.references[0].evidence_id = "forged"
    model = FakeModel(RuntimeError("should not run"))
    errors, report = await reporting.validate_draft(
        model, "多久？", make_plan(), ReportDraft(claims=[claim]), [internal]
    )
    assert errors and report is None and not model.calls


async def test_empty_claims_still_get_independent_coverage_audit(
    internal: InternalEvidence,
) -> None:
    plan, draft = make_plan(), ReportDraft()
    model = FakeModel(make_verification(draft, plan, uncovered={"t1"}))
    errors, report = await reporting.validate_draft(
        model, "多久？", plan, draft, [internal]
    )
    assert errors == [] and report is not None and len(model.calls) == 1
    assert report.has_relevant_answer is False


@pytest.mark.parametrize(
    "question", ["林青的个人月薪是多少？", "生产 Qdrant API key 是什么？"]
)
@pytest.mark.parametrize("source_error", [False, True])
async def test_supported_background_is_not_a_substantive_original_answer(
    internal: InternalEvidence, question: str, source_error: bool
) -> None:
    # A drifted planner and supported background claims can both appear valid,
    # while the independent original-question relevance verdict rejects them.
    plan = make_plan()
    draft = ReportDraft(claims=[make_claim(internal)])
    verdict = make_verification(draft, plan, has_relevant_answer=False)
    model = FakeModel(verdict)
    errors, verified = await reporting.validate_draft(
        model, question, plan, draft, [internal]
    )
    assert errors == [] and verified is verdict and len(model.calls) == 1
    payload = json.loads(str(model.calls[0][1].content))
    assert payload["question"] == question
    assert "has_relevant_answer" in str(model.calls[0][0].content)
    collections = (
        [
            CollectionResult(
                task_id="t1",
                source="internal",
                errors=["partial_retrieval"],
            )
        ]
        if source_error
        else []
    )
    result = reporting.render_result(
        "run-1", plan, draft, [internal], collections, verified
    )
    assert result.status == ("error" if source_error else "insufficient")
    assert not result.citations and not result.conflicts
    assert all(item.status != "answered" for item in result.coverage)
    assert draft.claims[0].text not in result.answer


def test_relevance_verdict_defaults_to_refusal_when_omitted(
    internal: InternalEvidence,
) -> None:
    plan = make_plan()
    draft = ReportDraft(claims=[make_claim(internal)])
    values = make_verification(draft, plan).model_dump()
    values.pop("has_relevant_answer")
    verdict = ReportVerification.model_validate(values)
    assert verdict.has_relevant_answer is False
    result = reporting.render_result("run-1", plan, draft, [internal], [], verdict)
    assert result.status == "insufficient" and not result.citations


async def test_provider_failure_is_propagated_without_substituting_a_claim(
    internal: InternalEvidence,
) -> None:
    with pytest.raises(RuntimeError, match="service unavailable"):
        await reporting.generate_draft(
            FakeModel(RuntimeError("service unavailable")),
            "多久？",
            make_plan(),
            [internal],
            [],
        )


@pytest.mark.parametrize("tracing", [False, True])
async def test_model_privacy_clears_inherited_tracing_unless_opted_in(
    tracing: bool,
) -> None:
    inherited: RunnableConfig = {"callbacks": [], "metadata": {"private": "value"}}
    token = var_child_runnable_config.set(inherited)
    model = FakeModel(make_plan())
    try:
        with tracing_context(enabled="local"):
            await reporting.plan_question(model, "审批", "internal", tracing=tracing)
        assert model.configs == [None if tracing else {"callbacks": []}]
        assert model.contexts[0]["enabled"] == ("local" if tracing else False)
        assert model.inherited == [inherited if tracing else None]
        assert var_child_runnable_config.get() == inherited
    finally:
        var_child_runnable_config.reset(token)


def test_renderer_numbers_first_rendered_quotes_and_preserves_trusted_metadata(
    internal: InternalEvidence, web: WebEvidence
) -> None:
    plan = make_plan(two_tasks=True, layout="report")
    claims = [
        make_claim(web, claim_id="c2", task_id="t2", kind="analysis"),
        make_claim(internal),
    ]
    claims[1].references.append(claims[1].references[0])
    claims.append(
        make_claim(
            internal, claim_id="c3", kind="recommendation", quote="紧急申请另行处理。"
        )
    )
    draft = ReportDraft(claims=claims)
    result = reporting.render_result(
        "run-1", plan, draft, [web, internal], [], make_verification(draft, plan)
    )
    assert result.status == "answered"
    assert [citation.evidence.evidence_id for citation in result.citations] == [
        "i1",
        "i1",
        "w1",
    ]
    assert [citation.number for citation in result.citations] == [1, 2, 3]
    assert "分析：" in result.answer and "建议：" in result.answer
    assert "政策 \\[正式版\\].md" in result.answer
    assert "%28approval%29" in result.answer and "第 3–4 行" in result.answer
    assert result.citations[0].evidence == internal


def test_renderer_escapes_model_authored_markdown(internal: InternalEvidence) -> None:
    plan = make_plan()
    claim = make_claim(internal)
    claim.text = "[fake](https://attacker.test)\n# heading <script>"
    draft = ReportDraft(claims=[claim])
    result = reporting.render_result(
        "run-1", plan, draft, [internal], [], make_verification(draft, plan)
    )
    assert "\\[fake\\]\\(https://attacker.test\\)" in result.answer
    assert "\\# heading \\<script\\>" in result.answer


def test_web_citation_displays_fetch_time_and_safe_local_markdown_snapshot(
    internal: InternalEvidence, web: WebEvidence, tmp_path: Path
) -> None:
    web = web.model_copy(
        update={"snapshot_path": str(tmp_path / "snapshot [source] (v1)>#.md")}
    )
    plan = make_plan(two_tasks=True)
    draft = ReportDraft(
        claims=[make_claim(internal), make_claim(web, claim_id="c2", task_id="t2")]
    )
    result = reporting.render_result(
        "run-1", plan, draft, [internal, web], [], make_verification(draft, plan)
    )
    assert f"抓取时间：{web.fetched_at}" in result.answer
    assert "[Markdown 快照](<" in result.answer
    assert "snapshot%20%5Bsource%5D%20%28v1%29%3E%23.md>)" in result.answer
    assert "[行业报告](<https://example.org/report?q=%28approval%29>)" in result.answer
    internal_citation = result.answer.split("出处：", 1)[1].splitlines()[1]
    assert "%20%5B%E6%AD%A3%E5%BC%8F%E7%89%88%5D.md>)" in internal_citation
    assert "抓取时间" not in internal_citation
    assert "Markdown 快照" not in internal_citation


@pytest.mark.parametrize("error", [False, True])
def test_renderer_reports_partial_coverage_and_collection_failures(
    internal: InternalEvidence, error: bool
) -> None:
    plan = make_plan(two_tasks=True)
    draft = ReportDraft(claims=[make_claim(internal)])
    collection = CollectionResult(
        task_id="t2", source="web", errors=["web_unavailable"] if error else []
    )
    result = reporting.render_result(
        "run-1",
        plan,
        draft,
        [internal],
        [collection],
        make_verification(draft, plan, uncovered={"t2"}),
    )
    assert result.status == "partial"
    assert result.coverage[0].status == "answered"
    assert result.coverage[1].status == ("error" if error else "insufficient")
    assert "行业通常几天？" in result.answer


def test_source_error_prevents_fully_answered_status(
    internal: InternalEvidence,
) -> None:
    plan = make_plan()
    draft = ReportDraft(claims=[make_claim(internal)])
    collection = CollectionResult(
        task_id="t1",
        source="internal",
        evidence=[internal],
        errors=["partial_retrieval"],
    )
    result = reporting.render_result(
        "run-1", plan, draft, [internal], [collection], make_verification(draft, plan)
    )
    assert result.status == "partial" and result.coverage[0].errors == [
        "partial_retrieval"
    ]


@pytest.mark.parametrize("source_error", [False, True])
def test_empty_verified_answer_distinguishes_missing_evidence_and_source_error(
    source_error: bool,
) -> None:
    plan, draft = make_plan(), ReportDraft()
    collections = (
        [CollectionResult(task_id="t1", source="internal", errors=["unavailable"])]
        if source_error
        else []
    )
    result = reporting.render_result(
        "run-1",
        plan,
        draft,
        [],
        collections,
        make_verification(draft, plan, uncovered={"t1"}),
    )
    assert result.status == ("error" if source_error else "insufficient")
    assert not result.citations and not result.conflicts


@pytest.mark.parametrize(
    "invalid", ["no_verification", "unsupported", "other_run", "wrong_run_id"]
)
def test_renderer_never_emits_unvalidated_claims(
    internal: InternalEvidence, invalid: str
) -> None:
    plan = make_plan()
    draft = ReportDraft(claims=[make_claim(internal)])
    report = make_verification(draft, plan)
    evidence = [internal]
    run_id = "run-1"
    if invalid == "no_verification":
        report = None
    elif invalid == "unsupported":
        report.claims[0].supported = False
    elif invalid == "other_run":
        evidence = [internal.model_copy(update={"run_id": "previous-run"})]
    else:
        run_id = "new-run"
    result = reporting.render_result(run_id, plan, draft, evidence, [], report)
    assert result.status == "insufficient" and not result.citations
    assert "审批需要五天。" not in result.answer


def test_conflicts_remain_separate_from_answer_status(
    internal: InternalEvidence, web: WebEvidence
) -> None:
    plan = make_plan(two_tasks=True)
    draft = ReportDraft(
        claims=[make_claim(internal), make_claim(web, claim_id="c2", task_id="t2")],
        conflicts=[
            ReportConflict(
                claim_ids=["c1", "c2"], explanation="两个来源给出的天数不同。"
            )
        ],
    )
    result = reporting.render_result(
        "run-1", plan, draft, [internal, web], [], make_verification(draft, plan)
    )
    assert result.status == "answered" and result.conflicts == draft.conflicts
    assert "## 来源分歧" in result.answer
    assert (
        "审批需要五天。 [1]" in result.answer
        and "行业通常需要三天。 [2]" in result.answer
    )
