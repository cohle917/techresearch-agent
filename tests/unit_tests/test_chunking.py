from dataclasses import dataclass

import pytest

from knowledge_agent.chunking import (
    MAX_TOKENS,
    OVERLAP_TOKENS,
    TokenizationError,
    TokenizerProtocol,
    chunk_document,
)
from knowledge_agent.models import Chunk, SourceLocation, TextBlock


@dataclass
class Encoding:
    offsets: list[tuple[int, int]]


class CharacterTokenizer:
    def encode(self, sequence: str, *, add_special_tokens: bool = False) -> Encoding:
        assert add_special_tokens is False
        return Encoding([(index, index + 1) for index in range(len(sequence))])


def _chunks(
    blocks: list[TextBlock],
    *,
    version: str = "version-1",
    tokenizer: TokenizerProtocol | None = None,
) -> list[Chunk]:
    return chunk_document(
        blocks,
        document_id="doc-1",
        version_id=version,
        source_name="source.txt",
        snapshot_path="C:/knowledge/source.txt",
        tokenizer=tokenizer or CharacterTokenizer(),
    )


def test_exact_token_windows_have_overlap_and_stable_versioned_ids() -> None:
    text = "".join(chr(0x4E00 + index) for index in range(1100))
    block = TextBlock(text=text, location=SourceLocation(kind="page", page=2))

    chunks = _chunks([block])

    assert len(chunks) == 4
    assert all(len(chunk.text) <= MAX_TOKENS for chunk in chunks)
    assert chunks[0].text == text[:400]
    assert chunks[1].text == text[340:740]
    assert chunks[2].text == text[680:1080]
    assert chunks[3].text == text[1020:]
    assert chunks[0].text[-OVERLAP_TOKENS:] == chunks[1].text[:OVERLAP_TOKENS]
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    assert [chunk.chunk_id for chunk in _chunks([block])] == [
        chunk.chunk_id for chunk in chunks
    ]
    assert _chunks([block], version="version-2")[0].chunk_id != chunks[0].chunk_id


def test_chunks_never_cross_pdf_page_boundary() -> None:
    blocks = [
        TextBlock(text="first page", location=SourceLocation(kind="page", page=1)),
        TextBlock(text="second page", location=SourceLocation(kind="page", page=2)),
    ]
    chunks = _chunks(blocks)
    assert [chunk.text for chunk in chunks] == ["first page", "second page"]
    assert [chunk.location.page for chunk in chunks] == [1, 2]


def test_line_ranges_follow_overlapping_chunks_with_original_crlf() -> None:
    text = "".join(f"{number:02}:" + "x" * 45 + "\r\n" for number in range(1, 21))
    block = TextBlock(text=text, location=SourceLocation(kind="lines", start=5, end=24))
    chunks = _chunks([block])
    assert chunks[0].text == text[:400]
    assert (chunks[0].location.start, chunks[0].location.end) == (5, 12)
    assert (chunks[1].location.start, chunks[1].location.end) == (11, 19)
    assert (chunks[2].location.start, chunks[2].location.end) == (18, 24)
    assert "\r\n" in chunks[0].text


def test_docx_paragraph_and_table_locations_are_preserved() -> None:
    location = SourceLocation(kind="table", table=3, start=2, end=2, heading="中文标题")
    chunks = _chunks([TextBlock(text="表格单元格 " * 100, location=location)])
    assert len(chunks) > 1
    assert all(chunk.location == location for chunk in chunks)


def test_empty_blocks_are_skipped() -> None:
    assert _chunks([TextBlock(text=" \n", location=SourceLocation(kind="lines"))]) == []


def test_invalid_offsets_fail_instead_of_fabricating_text() -> None:
    class BrokenTokenizer:
        def encode(
            self, sequence: str, *, add_special_tokens: bool = False
        ) -> Encoding:
            return Encoding([(0, len(sequence) + 1)])

    with pytest.raises(TokenizationError, match="usable character offsets"):
        _chunks(
            [TextBlock(text="evidence", location=SourceLocation(kind="lines"))],
            tokenizer=BrokenTokenizer(),
        )


def test_token_limit_is_rechecked_after_cutting_at_a_token_boundary() -> None:
    class BoundaryTokenizer(CharacterTokenizer):
        def encode(
            self, sequence: str, *, add_special_tokens: bool = False
        ) -> Encoding:
            encoding = super().encode(sequence, add_special_tokens=add_special_tokens)
            if sequence and not sequence.startswith("a"):
                encoding.offsets.insert(0, (0, 1))
            return encoding

    tokenizer = BoundaryTokenizer()
    text = "a" + "b" * 1100
    chunks = _chunks(
        [TextBlock(text=text, location=SourceLocation(kind="lines"))],
        tokenizer=tokenizer,
    )
    assert all(
        len(tokenizer.encode(chunk.text).offsets) <= MAX_TOKENS for chunk in chunks
    )
    assert chunks[-1].text.endswith(text[-20:])
