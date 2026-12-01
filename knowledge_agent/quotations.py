"""Offer bounded source spans and resolve selections without model transcription."""

import hashlib
import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field

MAX_QUOTE_LENGTH = 600


class SpanReference(BaseModel):
    """Select a program-issued span belonging to one retrieved source."""

    model_config = ConfigDict(extra="forbid")
    evidence_id: str = Field(min_length=1)
    span_id: str = Field(min_length=1)


class CitationSelectionError(ValueError):
    """Reject a selection outside the current evidence and span catalogue."""


@dataclass(frozen=True)
class QuoteSource:
    """Bind original text to a run or document-version scope."""

    evidence_id: str
    scope: str
    text: str


@dataclass(frozen=True)
class QuoteSpan:
    """Keep program-owned offsets into the unchanged source text."""

    span_id: str
    start: int
    end: int


def _line_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    while start < end:
        stop = min(start + MAX_QUOTE_LENGTH, end)
        if stop < end:
            boundaries = list(
                re.finditer(r"[。！？]|[.!?](?=\s)|\s+", text[start:stop])
            )
            # Prefer a natural boundary, without producing tiny fragments.
            if boundaries and boundaries[-1].end() >= MAX_QUOTE_LENGTH // 2:
                stop = start + boundaries[-1].end()
        spans.append((start, stop))
        start = stop
    return spans


def _source_spans(source: QuoteSource) -> list[QuoteSpan]:
    digest = hashlib.sha256(source.text.encode("utf-8")).hexdigest()
    spans: list[QuoteSpan] = []
    for line in re.finditer(r"[^\r\n]+", source.text):
        if not line.group().strip():
            continue
        for start, end in _line_spans(source.text, line.start(), line.end()):
            if not source.text[start:end].strip():
                continue
            identity = json.dumps(
                [source.scope, source.evidence_id, digest, start, end]
            )
            key = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
            spans.append(QuoteSpan(f"q_{key}", start, end))
    return spans


class QuoteCatalog:
    """Resolve only advertised spans from the current immutable evidence set."""

    def __init__(self, sources: list[QuoteSource]) -> None:
        """Build a catalogue without accepting duplicate evidence identities.

        Args:
            sources: Original retrieved text and its run or document-version scope.
        """
        self._sources = {source.evidence_id: source for source in sources}
        if len(self._sources) != len(sources):
            msg = "ambiguous_evidence_ids"
            raise CitationSelectionError(msg)
        self._spans = {
            source.evidence_id: {span.span_id: span for span in _source_spans(source)}
            for source in sources
        }

    def payload(self, evidence_id: str) -> list[dict[str, str]]:
        """Present selectable span IDs with their exact original text.

        Args:
            evidence_id: The source whose offered spans the model may select.
        """
        text = self._sources[evidence_id].text
        return [
            {"span_id": span.span_id, "text": text[span.start : span.end]}
            for span in self._spans[evidence_id].values()
        ]

    def resolve(self, reference: SpanReference) -> str:
        """Slice the original text only after checking both advertised IDs.

        Args:
            reference: A selection returned by the drafting model.

        Raises:
            CitationSelectionError: Either ID is outside this catalogue.
        """
        if reference.evidence_id not in self._sources:
            msg = "unknown_evidence_id"
            raise CitationSelectionError(msg)
        span = self._spans[reference.evidence_id].get(reference.span_id)
        if span is None:
            msg = "unknown_span_id"
            raise CitationSelectionError(msg)
        return self._sources[reference.evidence_id].text[span.start : span.end]
