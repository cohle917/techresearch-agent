"""Define immutable, per-task execution and billing policies."""

import hashlib
import json
import os
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MICROS = 1_000_000
ExecutionMode = Literal["auto", "direct", "research"]


class ExecutionStopped(RuntimeError):
    """Stop work with a public, content-free reason code."""

    def __init__(self, reason: str) -> None:
        """Retain a stable machine-readable reason."""
        self.reason = reason
        super().__init__(reason)


class ExecutionLimits(BaseModel):
    """Bound one logical task, including every resumed attempt."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    max_concurrency: int = Field(default=3, ge=1, le=32)
    max_iterations: int = Field(default=3, ge=1, le=20)
    max_model_calls: int = Field(default=24, ge=1, le=1000)
    max_tokens: int = Field(default=64_000, ge=1)
    max_cost_cny: Decimal = Field(default=Decimal("5"), gt=0)
    active_seconds: float = Field(default=300, gt=0)
    model_timeout: float = Field(default=60, gt=0)
    tool_timeout: float = Field(default=20, gt=0)
    cleanup_timeout: float = Field(default=5, gt=0, le=5)
    max_searches: int = Field(default=5, ge=0)
    max_results: int = Field(default=3, ge=1, le=3)
    max_output_tokens: int = Field(default=4096, ge=1)
    research_fraction: Decimal = Field(default=Decimal("0.75"), gt=0, le=1)

    @property
    def cost_micros(self) -> int:
        """Represent CNY as integer millionths without floating-point drift."""
        return int(self.max_cost_cny * MICROS)

    @classmethod
    def from_env(cls) -> "ExecutionLimits":
        """Load operator defaults only when starting a new logical task."""
        filename = os.getenv("RESEARCH_LIMITS_FILE", "")
        return (
            cls.model_validate_json(Path(filename).read_text(encoding="utf-8"))
            if filename
            else cls()
        )


class PriceCard(BaseModel):
    """Freeze operator-verified upper prices and a text token bound per task.

    Empty rates deliberately disable paid calls. A zero tool rate is an
    explicit declaration that the operator's plan has no marginal charge.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    version: str = "unconfigured"
    model: str = ""
    input_cny_per_million: Decimal | None = Field(default=None, ge=0)
    output_cny_per_million: Decimal | None = Field(default=None, ge=0)
    tavily_cny_per_search: Decimal | None = Field(default=None, ge=0)
    qdrant_cny_per_query: Decimal | None = Field(default=None, ge=0)
    tokenizer_path: str = ""
    tokenizer_sha256: str = ""
    # Includes role delimiters and provider-added tool/schema framing. This is
    # an operator-verified upper bound, not a characters-to-token approximation.
    framing_tokens_per_message: int = Field(default=64, ge=1)
    framing_tokens_per_request: int = Field(default=256, ge=1)

    @classmethod
    def from_env(cls, model: str, *, data_dir: Path | None = None) -> "PriceCard":
        """Read a price-card JSON file without changing the user's .env."""
        filename = os.getenv("RESEARCH_PRICE_CARD", "")
        if (
            not filename
            and data_dir is not None
            and (data_dir / "price-card.json").is_file()
        ):
            filename = str(data_dir / "price-card.json")
        if not filename:
            return cls(model=model)
        card = cls.model_validate_json(Path(filename).read_text(encoding="utf-8"))
        if card.model != model:
            raise ExecutionStopped("price_model_mismatch")
        return card

    def model_cost(self, input_tokens: int, output_tokens: int) -> int:
        """Return an upward-rounded reservation in millionths of CNY."""
        if self.input_cny_per_million is None or self.output_cny_per_million is None:
            raise ExecutionStopped("model_price_unavailable")
        amount = (
            input_tokens * self.input_cny_per_million
            + output_tokens * self.output_cny_per_million
        )
        return int(amount.to_integral_value(rounding=ROUND_CEILING))

    def tool_cost(self, name: str) -> int:
        """Reject unknown paid tools instead of silently treating them as free."""
        rates = {
            "tavily": self.tavily_cny_per_search,
            "qdrant": self.qdrant_cny_per_query,
            "qdrant_schema": Decimal(0),
            "fetch": Decimal(0),
        }
        value = rates.get(name)
        if value is None:
            raise ExecutionStopped("tool_price_unavailable")
        return int((value * MICROS).to_integral_value(rounding=ROUND_CEILING))

    def input_bound(self, payload: dict[str, object], messages: int) -> int:
        """Count with a hash-pinned model tokenizer and explicit framing bound.

        The shipped E5 retrieval tokenizer must never be used for LLM billing.
        Missing/unverified tokenizers fail closed before a provider request.
        """
        if not self.tokenizer_path or not self.tokenizer_sha256:
            raise ExecutionStopped("model_tokenizer_unavailable")
        from tokenizers import Tokenizer

        path = Path(self.tokenizer_path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.tokenizer_sha256:
            raise ExecutionStopped("model_tokenizer_hash_mismatch")
        tokenizer = Tokenizer.from_file(str(path))
        text = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return (
            len(tokenizer.encode(text).ids)
            + messages * self.framing_tokens_per_message
            + self.framing_tokens_per_request
        )


def fingerprint(value: object) -> str:
    """Hash a JSON contract without logging its potentially private contents."""
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()
