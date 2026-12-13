from pydantic import BaseModel

from src.ingestion.parser import ParsedElement


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    page_no: int
    section_title: str
    element_type: str  # "text" | "table"
    text: str


class StructureAwareChunker:
    def __init__(self, max_chars: int = 1000, overlap_chars: int = 150) -> None:
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_elements(self, elements: list[ParsedElement]) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        buffer_texts: list[str] = []
        buffer_len = 0
        current_meta: ParsedElement | None = None
        chunk_idx = 0

        def flush_buffer() -> None:
            nonlocal buffer_texts, buffer_len, current_meta, chunk_idx
            if not buffer_texts or current_meta is None:
                return
            combined = "\n\n".join(buffer_texts).strip()
            formatted = f"[Document: {current_meta.doc_id} | Section: {current_meta.section_title}]\n{combined}"
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{current_meta.doc_id}_p{current_meta.page_no}_c{chunk_idx}",
                    doc_id=current_meta.doc_id,
                    page_no=current_meta.page_no,
                    section_title=current_meta.section_title,
                    element_type="text",
                    text=formatted,
                )
            )
            chunk_idx += 1

            if self.overlap_chars > 0 and len(combined) > self.overlap_chars:
                tail = combined[-self.overlap_chars :]
                buffer_texts = [tail]
                buffer_len = len(tail)
            else:
                buffer_texts = []
                buffer_len = 0

        for el in elements:
            if el.element_type == "table":
                flush_buffer()
                buffer_texts = []
                buffer_len = 0
                formatted_table = f"[Document: {el.doc_id} | Section: {el.section_title} | Table]\n{el.content}"
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{el.doc_id}_p{el.page_no}_c{chunk_idx}",
                        doc_id=el.doc_id,
                        page_no=el.page_no,
                        section_title=el.section_title,
                        element_type="table",
                        text=formatted_table,
                    )
                )
                chunk_idx += 1
                continue

            if current_meta is not None and el.section_title != current_meta.section_title:
                flush_buffer()
                buffer_texts = []
                buffer_len = 0

            if not buffer_texts:
                current_meta = el

            if buffer_len + len(el.content) > self.max_chars and buffer_texts:
                flush_buffer()
                current_meta = el

            buffer_texts.append(el.content)
            buffer_len += len(el.content)

        flush_buffer()
        return chunks
