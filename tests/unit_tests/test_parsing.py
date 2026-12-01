from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from knowledge_agent.parsing import ParsingError, parse_document


def _pdf(path: Path, pages: list[str | None], *, encrypted: bool = False) -> None:
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=612, height=792)
        if text is None:
            continue
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        page[NameObject("/Resources")] = DictionaryObject(
            {
                NameObject("/Font"): DictionaryObject(
                    {NameObject("/F1"): writer._add_object(font)}
                )
            }
        )
        content = DecodedStreamObject()
        content.set_data(f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(content)
    if encrypted:
        writer.encrypt("secret")
    with path.open("wb") as stream:
        writer.write(stream)
    writer.close()


@pytest.mark.parametrize("suffix", [".txt", ".md", ".MD"])
def test_text_retains_utf8_original_newlines_and_line_numbers(
    tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"source{suffix}"
    text = "# 中文标题\r\n\r\n第二条 evidence\r\n"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode())

    blocks = parse_document(path)

    assert len(blocks) == 1
    assert blocks[0].text == text
    assert blocks[0].location.kind == "lines"
    assert (blocks[0].location.start, blocks[0].location.end) == (1, 3)


@pytest.mark.parametrize(
    "content,match", [(b" \n\t", "no extractable text"), (b"\xff", "UTF-8")]
)
def test_invalid_or_empty_text_has_clear_error(
    tmp_path: Path, content: bytes, match: str
) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(content)
    with pytest.raises(ParsingError, match=match):
        parse_document(path)


def test_pdf_uses_physical_page_numbers_across_blank_pages(tmp_path: Path) -> None:
    path = tmp_path / "source.pdf"
    _pdf(path, ["First page evidence", None, "Third page evidence"])

    blocks = parse_document(path)

    assert [block.location.page for block in blocks] == [1, 3]
    assert [block.text.strip() for block in blocks] == [
        "First page evidence",
        "Third page evidence",
    ]


def test_mixed_pdf_rejects_non_text_page_instead_of_losing_evidence(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mixed.pdf"
    _pdf(path, ["Searchable first page"])
    writer = PdfWriter(clone_from=path)
    page = writer.add_blank_page(width=612, height=792)
    stream = DecodedStreamObject()
    stream.set_data(b"q 100 0 0 100 0 0 cm Q")
    page[NameObject("/Contents")] = writer._add_object(stream)
    writer.write(path)
    writer.close()
    with pytest.raises(ParsingError, match="page 2.*OCR"):
        parse_document(path)


def test_encrypted_pdf_is_explicitly_rejected(tmp_path: Path) -> None:
    path = tmp_path / "encrypted.pdf"
    _pdf(path, ["Private text"], encrypted=True)
    with pytest.raises(ParsingError, match="Encrypted PDF"):
        parse_document(path)


@pytest.mark.parametrize("suffix", [".pdf", ".docx"])
def test_corrupt_binary_document_has_clear_error(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"broken{suffix}"
    path.write_bytes(b"not a document")
    with pytest.raises(ParsingError, match="Cannot parse document"):
        parse_document(path)


def test_docx_keeps_body_order_headings_and_table_row_locations(tmp_path: Path) -> None:
    path = tmp_path / "source.docx"
    document = Document()
    document.add_heading("Release policy", level=1)
    document.add_paragraph("")
    document.add_paragraph("Approvals take two days.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Team"
    table.cell(0, 1).text = "Owner"
    table.cell(1, 0).text = "Research"
    table.cell(1, 1).text = "Alice"
    document.add_paragraph("After the table.")
    document.save(path)

    blocks = parse_document(path)

    assert [block.text for block in blocks] == [
        "Release policy",
        "Approvals take two days.",
        "Team\tOwner",
        "Research\tAlice",
        "After the table.",
    ]
    assert [block.location.kind for block in blocks] == [
        "paragraph",
        "paragraph",
        "table",
        "table",
        "paragraph",
    ]
    assert blocks[1].location.start == 3
    assert blocks[-1].location.start == 4
    assert (blocks[3].location.table, blocks[3].location.start) == (1, 2)
    assert all(block.location.heading == "Release policy" for block in blocks)


def test_unsupported_and_missing_files_raise_parsing_errors(tmp_path: Path) -> None:
    with pytest.raises(ParsingError, match="Unsupported document type"):
        parse_document(tmp_path / "spreadsheet.xlsx")
    with pytest.raises(ParsingError, match="Cannot parse document"):
        parse_document(tmp_path / "missing.txt")
