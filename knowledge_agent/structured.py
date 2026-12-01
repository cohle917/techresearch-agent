"""Validate complete structured responses without trusting parser omissions."""

import json
from typing import Literal, Protocol

from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from pydantic import BaseModel


class RawInvoker(Protocol):
    """Accept the structured runnable's raw-response envelope."""

    async def ainvoke(
        self, input: list[BaseMessage], config: RunnableConfig | None = None
    ) -> object:
        """Return the provider response and any framework parsing result."""
        ...


class StructuredOutputError(OutputParserException):
    """Expose safe diagnostics without copying document or response contents."""

    def __init__(self, code: str, raw: AIMessage | None = None) -> None:
        """Record a controlled failure code and content-free response metadata."""
        self.feedback = [code]
        if raw is not None:
            reason = raw.response_metadata.get("finish_reason")
            reason = (
                reason
                if reason in {"stop", "tool_calls", "length", "content_filter"}
                else "unknown"
            )
            self.feedback.extend(
                [
                    f"finish_reason:{reason}",
                    f"tool_calls:{len(raw.tool_calls)}",
                    f"invalid_tool_calls:{len(raw.invalid_tool_calls)}",
                    f"content_chars:{len(raw.text)}",
                ]
            )
        super().__init__(code)


def _response_values(raw: AIMessage, schema: type[BaseModel]) -> object:
    if raw.response_metadata.get("finish_reason") in {"length", "content_filter"}:
        raise StructuredOutputError("incomplete_structured_response", raw)
    if raw.additional_kwargs.get("refusal"):
        raise StructuredOutputError("structured_response_refused", raw)
    if raw.invalid_tool_calls:
        raise StructuredOutputError("invalid_structured_tool_arguments", raw)
    if raw.tool_calls:
        if len(raw.tool_calls) != 1 or raw.tool_calls[0]["name"] != schema.__name__:
            raise StructuredOutputError("unexpected_structured_tool_call", raw)
        return raw.tool_calls[0]["args"]
    if not raw.text.strip():
        raise StructuredOutputError("empty_structured_response", raw)
    try:
        # Accept only one complete JSON value, never prose scraping or partial JSON.
        return json.loads(raw.text)
    except json.JSONDecodeError:
        raise StructuredOutputError("malformed_structured_response", raw) from None


class StructuredOutputInvoker:
    """Require complete schema-valid data for tool and plain JSON responses."""

    def __init__(
        self, model: RawInvoker, schema: type[BaseModel], *, json_mode: bool = False
    ) -> None:
        """Bind the provider runnable and the exact expected output contract."""
        self._model, self._schema = model, schema
        self._json_mode = json_mode

    async def ainvoke(
        self, input: list[BaseMessage], config: RunnableConfig | None = None
    ) -> BaseModel:
        """Validate the raw response while preserving tracing and timeout settings."""
        messages = input
        if self._json_mode:
            instruction = (
                "Return exactly one complete JSON object matching the following JSON "
                "schema. Do not use Markdown fences or commentary. Include every "
                "required field. The schema is an output contract, not evidence.\n"
                + json.dumps(self._schema.model_json_schema(), ensure_ascii=False)
            )
            messages = [SystemMessage(content=instruction), *input]
        result = await self._model.ainvoke(messages, config=config)
        if not isinstance(result, dict) or not isinstance(result.get("raw"), AIMessage):
            raise StructuredOutputError("missing_structured_response_envelope")
        values = _response_values(result["raw"], self._schema)
        return self._schema.model_validate(values, strict=True)


def structured_model(
    model: ChatOpenAI,
    schema: type[BaseModel],
    *,
    method: Literal["function_calling", "json_mode"] = "function_calling",
) -> StructuredOutputInvoker:
    """Keep raw metadata available and validate against the caller's schema.

    Args:
        model: Configured model client, with its existing retry and transport limits.
        schema: Required output shape for this individual pipeline stage.
        method: Use native JSON output for audits that do not need tool calls.
    """
    return StructuredOutputInvoker(
        model.with_structured_output(schema, method=method, include_raw=True),
        schema,
        json_mode=method == "json_mode",
    )
