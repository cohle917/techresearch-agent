"""Protect structured boundaries against silent parser omissions and truncation."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError, create_model

from knowledge_agent.structured import StructuredOutputError, StructuredOutputInvoker
from research_assistant.models import ReportVerification

VALUES = {
    "claims": [{"claim_id": "c1", "supported": True, "reason": ""}],
    "tasks": [{"task_id": "t1", "covered": True}],
    "conflicts_complete": True,
    "conflicts_supported": True,
    "has_relevant_answer": True,
}


class RawModel:
    def __init__(self, raw, *, parsed=None):
        self.result = {"raw": raw, "parsed": parsed, "parsing_error": None}
        self.calls = []

    async def ainvoke(self, input, config=None):
        self.calls.append((input, config))
        return self.result


def tool_response(**updates):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "ReportVerification",
                "args": VALUES,
                "id": "call-verification",
            }
        ],
        **updates,
    )


@pytest.mark.parametrize(
    "raw", [tool_response(), AIMessage(content=json.dumps(VALUES))]
)
async def test_complete_raw_data_survives_a_missing_framework_parse(raw):
    model = RawModel(raw)
    result = await StructuredOutputInvoker(model, ReportVerification).ainvoke(
        [HumanMessage(content="Audit")], config={"callbacks": []}
    )
    assert isinstance(result, ReportVerification) and result.model_dump() == VALUES
    assert len(model.calls) == 1 and model.calls[0][1] == {"callbacks": []}


async def test_parsed_object_class_identity_does_not_control_validation():
    stale_class = create_model(
        "ReportVerification",
        **{
            name: (field.annotation, field.default)
            for name, field in ReportVerification.model_fields.items()
        },
    )
    stale = stale_class.model_validate(VALUES)
    assert not isinstance(stale, ReportVerification)
    model = RawModel(tool_response(), parsed=stale)
    result = await StructuredOutputInvoker(model, ReportVerification).ainvoke([])
    assert type(result) is ReportVerification and result.model_dump() == VALUES


@pytest.mark.parametrize(
    "raw,code",
    [
        (AIMessage(content=""), "empty_structured_response"),
        (AIMessage(content=json.dumps(VALUES)[:-1]), "malformed_structured_response"),
        (
            AIMessage(content="Explanation first. " + json.dumps(VALUES)),
            "malformed_structured_response",
        ),
        (
            tool_response(response_metadata={"finish_reason": "length"}),
            "incomplete_structured_response",
        ),
        (
            tool_response(response_metadata={"finish_reason": "content_filter"}),
            "incomplete_structured_response",
        ),
        (
            AIMessage(content="", additional_kwargs={"refusal": "refused"}),
            "structured_response_refused",
        ),
        (
            AIMessage(
                content="",
                invalid_tool_calls=[
                    {
                        "name": "ReportVerification",
                        "args": "{",
                        "id": "bad",
                        "error": "invalid",
                    }
                ],
            ),
            "invalid_structured_tool_arguments",
        ),
        (
            AIMessage(
                content="",
                tool_calls=[{"name": "OtherTool", "args": VALUES, "id": "bad"}],
            ),
            "unexpected_structured_tool_call",
        ),
        (
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "ReportVerification", "args": VALUES, "id": str(i)}
                    for i in range(2)
                ],
            ),
            "unexpected_structured_tool_call",
        ),
    ],
)
async def test_invalid_raw_response_is_not_rescued_by_a_parsed_success(raw, code):
    model = RawModel(raw, parsed=ReportVerification.model_validate(VALUES))
    with pytest.raises(StructuredOutputError) as failure:
        await StructuredOutputInvoker(model, ReportVerification).ainvoke([])
    assert failure.value.feedback[0] == code


@pytest.mark.parametrize(
    "values",
    [
        {},
        {**VALUES, "conflicts_complete": "yes"},
        {**VALUES, "claims": [{"claim_id": "c1", "supported": "true"}]},
        {**VALUES, "invented_field": "untrusted"},
    ],
)
async def test_raw_json_still_requires_the_full_typed_verdict_contract(values):
    with pytest.raises(ValidationError):
        await StructuredOutputInvoker(
            RawModel(AIMessage(content=json.dumps(values))), ReportVerification
        ).ainvoke([])


async def test_failure_diagnostics_exclude_response_text_and_document_content():
    private = "PRIVATE_DOCUMENT_AND_SECRET_VALUE"
    model = RawModel(
        AIMessage(content=private, response_metadata={"finish_reason": private})
    )
    with pytest.raises(StructuredOutputError) as failure:
        await StructuredOutputInvoker(model, ReportVerification).ainvoke([])
    assert private not in str(failure.value) + json.dumps(failure.value.feedback)
    assert "finish_reason:unknown" in failure.value.feedback


async def test_json_audit_supplies_schema_without_changing_original_messages():
    model = RawModel(AIMessage(content=json.dumps(VALUES)))
    messages = [HumanMessage(content="PRIVATE_EVIDENCE")]
    result = await StructuredOutputInvoker(
        model, ReportVerification, json_mode=True
    ).ainvoke(messages)
    sent = model.calls[0][0]
    assert isinstance(result, ReportVerification) and len(messages) == 1
    assert sent[0].type == "system" and "JSON" in sent[0].content
    assert '"has_relevant_answer"' in sent[0].content
    assert "PRIVATE_EVIDENCE" not in sent[0].content and sent[1:] == messages


async def test_extra_closing_brace_in_provider_tool_arguments_is_explicitly_rejected():
    raw = AIMessage(
        content="",
        additional_kwargs={
            "tool_calls": [
                {
                    "id": "bad-provider-call",
                    "type": "function",
                    "function": {
                        "name": "ReportVerification",
                        "arguments": json.dumps(VALUES) + "}",
                    },
                }
            ]
        },
    )
    assert len(raw.invalid_tool_calls) == 1 and not raw.tool_calls
    with pytest.raises(StructuredOutputError) as failure:
        await StructuredOutputInvoker(RawModel(raw), ReportVerification).ainvoke([])
    assert failure.value.feedback[0] == "invalid_structured_tool_arguments"
