"""Check real model span selection against fixed Markdown source evidence."""

import hashlib
import os

import pytest
from langchain_openai import ChatOpenAI

from knowledge_agent import answering
from knowledge_agent.answering import answer_question, create_models
from knowledge_agent.config import Settings
from knowledge_agent.models import Evidence, SourceLocation
from research_assistant import reporting
from research_assistant.models import (
    InternalEvidence,
    ResearchPlan,
    ResearchTask,
    WebEvidence,
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_QUOTE_SPAN_CLOUD_TESTS") != "1",
        reason="Set RUN_QUOTE_SPAN_CLOUD_TESTS=1 to call the configured model service.",
    ),
]


@pytest.fixture
async def model_clients(monkeypatch):
    models = []

    def managed_model(**kwargs):
        model = ChatOpenAI(**kwargs)
        models.append(model)
        return model

    monkeypatch.setattr(answering, "ChatOpenAI", managed_model)
    monkeypatch.setattr(reporting, "ChatOpenAI", managed_model)
    try:
        yield
    finally:
        for model in models:
            await model.root_async_client.close()
            model.root_client.close()


async def test_internal_model_selects_original_markdown(tmp_path, model_clients):
    text = "| **报销审批期限** | 五个工作日 | 紧急申请另行处理 |"
    source = tmp_path / "policy.md"
    source.write_text(text, encoding="utf-8")
    evidence = Evidence(
        document_id="policy",
        version_id="v1",
        chunk_id="policy-v1-0",
        source_name=source.name,
        snapshot_path=str(source),
        text=text,
        location=SourceLocation(kind="lines", start=1, end=1),
    )
    drafter, verifier = create_models(Settings.from_env())
    result = await answer_question(
        "一般报销审批期限是多少？", [evidence], drafter, verifier
    )
    assert result.status == "answered" and result.citations
    assert all(item.quote == text for item in result.citations)
    (tmp_path / "internal_answer.json").write_text(
        result.citations[0].model_dump_json(indent=2), encoding="utf-8"
    )


async def test_unified_models_select_links_and_table_with_independent_audit(
    tmp_path, model_clients
):
    internal_text = "本系统目标恢复时间（RTO）为4小时。"
    web_text = (
        "[Encrypt all backup data](https://example.org/encryption) at rest and in transit.\n"
        "| **Test restores on a scheduled cadence** | Only tested restores confirm recoverability | All tiers |"
    )
    evidence = [
        InternalEvidence(
            evidence_id="internal:policy-v1",
            run_id="span-cloud-run",
            text=internal_text,
            source_name="policy.md",
            snapshot_path=str(tmp_path / "policy.md"),
            content_hash=hashlib.sha256(internal_text.encode()).hexdigest(),
            location=SourceLocation(kind="lines", start=1, end=1),
            document_id="policy",
            version_id="v1",
            chunk_id="policy-v1",
        ),
        WebEvidence(
            evidence_id="web:guidance",
            run_id="span-cloud-run",
            text=web_text,
            source_name="Fixed public guidance",
            snapshot_path=str(tmp_path / "web.md"),
            content_hash=hashlib.sha256(web_text.encode()).hexdigest(),
            location=SourceLocation(kind="lines", start=1, end=2),
            url="https://example.org/backup",
            fetched_at="2026-10-27T00:00:00Z",
            raw_snapshot_path=str(tmp_path / "web.raw"),
            raw_content_hash="fixture",
        ),
    ]
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                task_id="t1",
                question="内部RTO是多少？",
                internal_query="RTO",
                require_internal=True,
            ),
            ResearchTask(
                task_id="t2",
                question="公开材料提出哪些加密及恢复测试建议？",
                web_query="backup encryption restore tests",
            ),
        ]
    )
    _, drafter, verifier = reporting.create_models(Settings.from_env())
    question = "内部RTO是多少？公开材料对备份加密和恢复测试分别有何建议？分别引用。"
    draft = await reporting.generate_draft(drafter, question, plan, evidence, [])
    assert not reporting.citation_errors(plan, draft, evidence)
    errors, audit = await reporting.validate_draft(
        verifier, question, plan, draft, evidence
    )
    assert not errors and audit is not None and audit.has_relevant_answer
    assert all(item.covered for item in audit.tasks)
    quotes = [ref.quote for claim in draft.claims for ref in claim.references]
    assert any(
        "[Encrypt all backup data](https://example.org/encryption)" in quote
        for quote in quotes
    )
    assert any("| **Test restores" in quote for quote in quotes)
    (tmp_path / "unified_draft.json").write_text(
        draft.model_dump_json(indent=2), encoding="utf-8"
    )
    (tmp_path / "unified_audit.json").write_text(
        audit.model_dump_json(indent=2), encoding="utf-8"
    )
