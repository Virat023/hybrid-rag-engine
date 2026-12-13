from pathlib import Path

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption
from pydantic import BaseModel


class ParsedElement(BaseModel):
    doc_id: str
    page_no: int
    section_title: str
    element_type: str  # "text" | "table"
    content: str


class DocumentParser:
    def __init__(self, do_ocr: bool = False) -> None:
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = do_ocr
        pipeline_options.do_table_structure = True
        self.converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

    def parse_file(self, file_path: str | Path) -> list[ParsedElement]:
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {path}")

        result = self.converter.convert(path)
        doc = result.document

        elements: list[ParsedElement] = []
        current_section = "Introduction"

        for item, _level in doc.iterate_items():
            page_no = item.prov[0].page_no if getattr(item, "prov", None) else 1
            label = str(getattr(item, "label", "")).lower()

            if "section_header" in label or "title" in label:
                header_text = getattr(item, "text", "").strip()
                if header_text:
                    current_section = header_text
                continue

            if "table" in label:
                md_table = item.export_to_markdown(doc=doc).strip()
                if md_table:
                    elements.append(
                        ParsedElement(
                            doc_id=path.stem,
                            page_no=page_no,
                            section_title=current_section,
                            element_type="table",
                            content=md_table,
                        )
                    )
            else:
                text = getattr(item, "text", "").strip()
                if text:
                    elements.append(
                        ParsedElement(
                            doc_id=path.stem,
                            page_no=page_no,
                            section_title=current_section,
                            element_type="text",
                            content=text,
                        )
                    )

        return elements
