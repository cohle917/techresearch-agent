"""Split source blocks into bounded, traceable token windows."""

from bisect import bisect_right
from collections.abc import Iterator
from functools import lru_cache
from typing import Protocol
from uuid import NAMESPACE_URL, uuid5

from knowledge_agent.models import Chunk, SourceLocation, TextBlock
from knowledge_agent.parsing import PARSING_FINGERPRINT

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
MAX_TOKENS = 400
OVERLAP_TOKENS = 60
CHUNKING_FINGERPRINT = f"{PARSING_FINGERPRINT}:source-blocks-v1:{EMBEDDING_MODEL}:{MAX_TOKENS}:{OVERLAP_TOKENS}"


class TokenizationError(ValueError):
    """Report a tokenizer initialization or offset mapping failure."""


class EncodingProtocol(Protocol):
    """Expose the character offsets required for exact source slicing."""

    @property
    def offsets(self) -> list[tuple[int, int]]:
        """Return original-text spans for the encoded tokens."""
        ...


class TokenizerProtocol(Protocol):
    """Allow offline tokenizers to supply source offset mappings."""

    def encode(
        self, sequence: str, *, add_special_tokens: bool = False
    ) -> EncodingProtocol:
        """Encode a source string without synthetic start or end tokens."""
        ...


@lru_cache(maxsize=1)
def load_tokenizer() -> TokenizerProtocol:
    """Load the model tokenizer on first use, never during import.

    Raises:
        TokenizationError: If the tokenizer cannot be downloaded or loaded.
    """
    try:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_pretrained(EMBEDDING_MODEL)
        tokenizer.no_truncation()
        tokenizer.no_padding()
        return tokenizer
    except Exception as exc:
        msg = "Cannot load the embedding tokenizer; check the local cache or Hugging Face access."
        raise TokenizationError(msg) from exc


def _offsets(tokenizer: TokenizerProtocol, text: str) -> list[tuple[int, int]]:
    try:
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    except Exception as exc:
        msg = f"Cannot tokenize document text ({type(exc).__name__})."
        raise TokenizationError(msg) from exc
    if not offsets or any(not 0 <= start < end <= len(text) for start, end in offsets):
        msg = "Tokenizer returned no usable character offsets for nonempty source text."
        raise TokenizationError(msg)
    if any(current[0] < previous[0] for previous, current in zip(offsets, offsets[1:])):
        msg = "Tokenizer returned nonmonotonic source offsets."
        raise TokenizationError(msg)
    return offsets


def _windows(text: str, tokenizer: TokenizerProtocol) -> Iterator[tuple[int, int]]:
    offsets = _offsets(tokenizer, text)
    first = 0
    while first < len(offsets):
        last = min(first + MAX_TOKENS, len(offsets))
        start = 0 if first == 0 else offsets[first][0]
        end = len(text) if last == len(offsets) else offsets[last][0]
        while len(_offsets(tokenizer, text[start:end])) > MAX_TOKENS and last > first:
            last -= 1
            end = offsets[last][0]
        if last <= first or end <= start:
            msg = "Tokenizer cannot split source text within the token limit."
            raise TokenizationError(msg)
        yield start, end
        if last == len(offsets):
            break
        first = max(first + 1, last - OVERLAP_TOKENS)


def _location(block: TextBlock, start: int, end: int) -> SourceLocation:
    if block.location.kind != "lines":
        return block.location
    starts = [0]
    for line in block.text.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return block.location.model_copy(
        update={
            "start": block.location.start + bisect_right(starts, start) - 1,
            "end": block.location.start + bisect_right(starts, end - 1) - 1,
        }
    )


def _make_chunk(
    block: TextBlock, start: int, end: int, *, ordinal: int, **identity: str
) -> Chunk:
    text = block.text[start:end]
    chunk_id = str(
        uuid5(
            NAMESPACE_URL,
            f"{identity['document_id']}:{identity['version_id']}:{ordinal}:{start}:{end}",
        )
    )
    return Chunk(
        chunk_id=chunk_id, text=text, location=_location(block, start, end), **identity
    )


def chunk_document(
    blocks: list[TextBlock],
    *,
    document_id: str,
    version_id: str,
    source_name: str,
    snapshot_path: str,
    tokenizer: TokenizerProtocol | None = None,
) -> list[Chunk]:
    """Chunk each source block without crossing a page or losing exact text.

    Args:
        blocks: Ordered, located source text from the document parser.
        document_id: Stable document identity.
        version_id: Immutable content version.
        source_name: User-visible original filename.
        snapshot_path: Local copy referenced by citations.
        tokenizer: Optional tokenizer for offline use or testing.

    Returns:
        Deterministic chunks containing at most 400 tokens, overlapping by 60.

    Raises:
        TokenizationError: If tokenizer initialization or source offsets fail.
    """
    if not any(block.text.strip() for block in blocks):
        return []
    active_tokenizer = tokenizer or load_tokenizer()
    identity = dict(
        document_id=document_id,
        version_id=version_id,
        source_name=source_name,
        snapshot_path=snapshot_path,
    )
    return [
        _make_chunk(block, start, end, ordinal=ordinal, **identity)
        for ordinal, block in enumerate(blocks)
        if block.text.strip()
        for start, end in _windows(block.text, active_tokenizer)
    ]
