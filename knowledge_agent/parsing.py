"""Extract document text while keeping physical source positions."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING

from knowledge_agent.models import SourceLocation, TextBlock

if TYPE_CHECKING:
    from docx.table import Table

PARSING_FINGERPRINT = "pdf-docx-lines-v1"


class ParsingError(ValueError):
    """Report an unsupported or unreadable document."""


def _text_blocks(path: Path) -> list[TextBlock]:
    text = path.read_bytes().decode("utf-8-sig")
    location = SourceLocation(kind="lines", start=1, end=max(1, len(text.splitlines())))
    return [TextBlock(text=text, location=location)] if text.strip() else []


def _pdf_blocks(path: Path) -> list[TextBlock]:
    from pypdf import PdfReader

    with closing(PdfReader(path, strict=True)) as reader:
        if reader.is_encrypted:
            msg = "Encrypted PDF files are unsupported; provide an unencrypted copy."
            raise ParsingError(msg)
        blocks = []
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            if text.strip():
                location = SourceLocation(kind="page", page=number)
                blocks.append(TextBlock(text=text, location=location))
            else:
                content = page.get_contents()
                if (content is not None and content.get_data().strip()) or len(
                    page.images
                ):
                    msg = f"PDF page {number} has no extractable text; OCR is required."
                    raise ParsingError(msg)
        return blocks


def _docx_blocks(path: Path) -> list[TextBlock]:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(path)
    blocks: list[TextBlock] = []
    heading = ""
    paragraph_number = table_number = 0
    for element in document.element.body.iterchildren():
        if element.tag == qn("w:p"):
            paragraph_number += 1
            paragraph = Paragraph(element, document)
            if paragraph.style and paragraph.style.name.startswith(
                ("Heading", "Title")
            ):
                heading = paragraph.text
            location = SourceLocation(
                kind="paragraph",
                start=paragraph_number,
                end=paragraph_number,
                heading=heading,
            )
            if paragraph.text.strip():
                blocks.append(TextBlock(text=paragraph.text, location=location))
        elif element.tag == qn("w:tbl"):
            table_number += 1
            blocks.extend(
                _table_blocks(Table(element, document), table_number, heading)
            )
    return blocks


def _table_blocks(table: Table, number: int, heading: str) -> list[TextBlock]:
    blocks = []
    for row_number, row in enumerate(table.rows, 1):
        text = "\t".join(cell.text for cell in row.cells)
        if text.strip():
            location = SourceLocation(
                kind="table",
                table=number,
                start=row_number,
                end=row_number,
                heading=heading,
            )
            blocks.append(TextBlock(text=text, location=location))
    return blocks


def parse_document(path: Path) -> list[TextBlock]:
    """Parse a supported file into text blocks with original positions.

    Args:
        path: A PDF, DOCX, Markdown, or UTF-8 plain text document.

    Returns:
        Nonempty source blocks in document order.

    Raises:
        ParsingError: If the file is empty, unsupported, scanned, or unreadable.
    """
    parsers = {
        ".pdf": _pdf_blocks,
        ".docx": _docx_blocks,
        ".md": _text_blocks,
        ".txt": _text_blocks,
    }
    parser = parsers.get(path.suffix.lower())
    if parser is None:
        msg = f"Unsupported document type: {path.suffix or '(none)'}."
        raise ParsingError(msg)
    try:
        blocks = parser(path)
    except ParsingError:
        raise
    except UnicodeDecodeError as exc:
        msg = f"Document {path.name} is not valid UTF-8."
        raise ParsingError(msg) from exc
    except Exception as exc:
        msg = f"Cannot parse document {path.name} ({type(exc).__name__})."
        raise ParsingError(msg) from exc
    if not blocks:
        msg = f"Document {path.name} contains no extractable text."
        raise ParsingError(msg)
    return blocks
