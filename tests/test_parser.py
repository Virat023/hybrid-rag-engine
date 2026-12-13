from pathlib import Path

import pytest

from src.ingestion.parser import DocumentParser, ParsedElement


def test_parser_missing_file():
    parser = DocumentParser()
    with pytest.raises(FileNotFoundError):
        parser.parse_file("data/raw/does_not_exist.pdf")


def test_parser_extracts_elements():
    raw_dir = Path("data/raw")
    pdfs = sorted(raw_dir.glob("*.pdf"))
    assert len(pdfs) > 0, "Expected downloaded PDFs in data/raw/"

    parser = DocumentParser()
    elements = parser.parse_file(pdfs[0])

    assert len(elements) > 0
    assert all(isinstance(el, ParsedElement) for el in elements)

    tables = [el for el in elements if el.element_type == "table"]
    print(f"\nParsed {len(elements)} elements ({len(tables)} tables) from {pdfs[0].name}")
    if tables:
        print("Sample extracted Markdown table:\n", tables[0].content[:400])
