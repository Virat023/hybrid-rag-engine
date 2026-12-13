import time
from pathlib import Path

from src.ingestion.chunker import StructureAwareChunker
from src.ingestion.parser import DocumentParser
from src.retrieval.vector_store import HybridVectorStore

RAW_DIR = Path("data/raw")


def main() -> None:
    pdfs = sorted(RAW_DIR.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {RAW_DIR}")

    parser = DocumentParser(do_ocr=False)
    chunker = StructureAwareChunker(max_chars=1000, overlap_chars=150)
    store = HybridVectorStore(collection_name="rag_documents", storage_path="data/qdrant_db")

    total_chunks = 0
    total_tables = 0
    t0 = time.perf_counter()

    for pdf_path in pdfs:
        doc_start = time.perf_counter()
        print(f"Parsing {pdf_path.name} ...")
        elements = parser.parse_file(pdf_path)
        chunks = chunker.chunk_elements(elements)
        tables_count = sum(1 for c in chunks if c.element_type == "table")

        indexed = store.index_chunks(chunks)
        total_chunks += indexed
        total_tables += tables_count
        elapsed = time.perf_counter() - doc_start
        print(f"  -> Indexed {indexed} chunks ({tables_count} tables) in {elapsed:.1f}s")

    total_time = time.perf_counter() - t0
    print(f"\nIngestion complete! Total indexed: {total_chunks} chunks ({total_tables} tables) across {len(pdfs)} PDFs in {total_time:.1f}s.")


if __name__ == "__main__":
    main()
