from src.ingestion.chunker import StructureAwareChunker
from src.ingestion.parser import ParsedElement
from src.retrieval.vector_store import HybridVectorStore


def test_chunker_keeps_tables_atomic():
    elements = [
        ParsedElement(
            doc_id="paper1",
            page_no=1,
            section_title="Methodology",
            element_type="text",
            content="We evaluate partial monotonicity under nested instrumental variables.",
        ),
        ParsedElement(
            doc_id="paper1",
            page_no=2,
            section_title="Results",
            element_type="table",
            content="| Population | D(0) | D(1) |\n| --- | --- | --- |\n| AT-NT | 1 | 0 |",
        ),
    ]
    chunker = StructureAwareChunker(max_chars=500, overlap_chars=50)
    chunks = chunker.chunk_elements(elements)

    assert len(chunks) == 2
    assert chunks[0].element_type == "text"
    assert chunks[1].element_type == "table"
    assert "| AT-NT | 1 | 0 |" in chunks[1].text


def test_hybrid_vector_store_rrf_search():
    elements = [
        ParsedElement(
            doc_id="paper1",
            page_no=1,
            section_title="Overview",
            element_type="text",
            content="Latent populations include never-takers, always-takers, and compliers.",
        ),
        ParsedElement(
            doc_id="paper1",
            page_no=2,
            section_title="Identification",
            element_type="table",
            content="| Code | Meaning |\n| --- | --- |\n| AT-NT | always-taker-never-taker |",
        ),
    ]
    chunks = StructureAwareChunker().chunk_elements(elements)
    store = HybridVectorStore(collection_name="test_hybrid", storage_path=None)
    indexed = store.index_chunks(chunks)

    assert indexed == 2
    hits = store.search_hybrid("What does AT-NT stand for?", top_k=2)
    assert len(hits) == 2
    assert hits[0]["element_type"] == "table"
    print("\nTop hybrid hit:", hits[0]["chunk_id"], "score:", round(hits[0]["score"], 4))
