"""Prove that span selection preserves original text and cannot cross sources."""

import pytest
from pydantic import ValidationError

from knowledge_agent.quotations import (
    CitationSelectionError,
    QuoteCatalog,
    QuoteSource,
    SpanReference,
)


@pytest.mark.parametrize(
    "text",
    [
        "[Encrypt all backup data](https://example.org/a_(b)) at rest.",
        "| **Frequency** | 24 hours |\r\n| Exceptions | 12 hours |",
        "审批须在五日完成。\n\n紧急申请除外。",
        "Unicode: e\u0301 / é / \U0001f9ea / nonbreaking\u00a0space.",
        "x" * 1601,
        "first " * 220 + "last.",
        "甲" * 590 + "。" + "乙" * 640,
        "same text\nsame text",
    ],
)
def test_catalogue_extracts_original_bounded_spans_without_normalization(text):
    catalog = QuoteCatalog([QuoteSource("e1", "run-1", text)])
    payload = catalog.payload("e1")
    assert len({item["span_id"] for item in payload}) == len(payload)
    for item in payload:
        quote = catalog.resolve(
            SpanReference(evidence_id="e1", span_id=item["span_id"])
        )
        assert quote == item["text"] and quote in text
        assert quote.strip() and len(quote) <= 600
    # No source words or punctuation are lost at the length boundaries.
    assert "".join("".join(item["text"].split()) for item in payload) == "".join(
        text.split()
    )


def test_ids_bind_text_scope_and_evidence_identity():
    original = QuoteSource("e1", "run-1", "Original 12 requests.")
    catalog = QuoteCatalog([original, QuoteSource("e2", "run-1", original.text)])
    reference = SpanReference(
        evidence_id="e1", span_id=catalog.payload("e1")[0]["span_id"]
    )
    assert catalog.resolve(reference) == original.text
    with pytest.raises(CitationSelectionError, match="unknown_span_id"):
        catalog.resolve(reference.model_copy(update={"evidence_id": "e2"}))
    for source in [
        QuoteSource("e1", "run-2", original.text),
        QuoteSource("e1", "run-1", "Original 21 requests."),
    ]:
        with pytest.raises(CitationSelectionError, match="unknown_span_id"):
            QuoteCatalog([source]).resolve(reference)


def test_ambiguous_evidence_and_unknown_references_are_rejected():
    source = QuoteSource("e1", "v1", "Original.")
    with pytest.raises(CitationSelectionError, match="ambiguous_evidence_ids"):
        QuoteCatalog([source, source])
    with pytest.raises(CitationSelectionError, match="unknown_evidence_id"):
        QuoteCatalog([source]).resolve(
            SpanReference(evidence_id="missing", span_id="missing")
        )


@pytest.mark.parametrize("extra", [{"quote": "invented"}, {"start": 0, "end": 12}])
def test_model_cannot_override_program_text_or_offsets(extra):
    with pytest.raises(ValidationError):
        SpanReference.model_validate({"evidence_id": "e1", "span_id": "s1", **extra})
