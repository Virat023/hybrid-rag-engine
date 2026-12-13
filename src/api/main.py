import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generation.generator import GroundedGenerator
from src.generation.verifier import GroundingVerifier, VerificationReport
from src.ingestion.chunker import StructureAwareChunker
from src.ingestion.parser import DocumentParser
from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_store import HybridVectorStore

services: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    services["parser"] = DocumentParser(do_ocr=False)
    services["chunker"] = StructureAwareChunker(max_chars=1000, overlap_chars=150)
    services["store"] = HybridVectorStore(collection_name="rag_documents", storage_path="data/qdrant_db")
    services["reranker"] = CrossEncoderReranker()
    services["generator"] = GroundedGenerator()
    services["verifier"] = GroundingVerifier()
    yield
    services.clear()


app = FastAPI(
    title="Hybrid Document Intelligence & RAG Engine",
    description="Layout-aware PDF ingestion, Dense + BM25 RRF retrieval, ONNX cross-encoder reranking, and citation-verified generation.",
    version="0.1.0",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, description="User question to answer from indexed documents")
    top_k: int = Field(default=5, ge=1, le=20)
    use_reranker: bool = Field(default=True)


class CitationSource(BaseModel):
    chunk_id: str
    doc_id: str
    page_no: int
    section_title: str
    element_type: str
    score: float
    rerank_score: float | None = None
    excerpt: str


class QueryResponse(BaseModel):
    query: str
    answer: str
    model_used: str
    verification: VerificationReport
    latency_ms: float
    sources: list[CitationSource]


class IngestRequest(BaseModel):
    file_path: str = Field(..., description="Path to a PDF file on disk to parse and index")


@app.get("/health")
def health_check() -> dict:
    return {"status": "ok", "collection": "rag_documents"}


@app.post("/query", response_model=QueryResponse)
def query_rag(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    store: HybridVectorStore = services["store"]
    reranker: CrossEncoderReranker = services["reranker"]
    generator: GroundedGenerator = services["generator"]
    verifier: GroundingVerifier = services["verifier"]

    candidates = store.search_hybrid(req.query, top_k=max(req.top_k * 3, 15))
    ranked = reranker.rerank(req.query, candidates, top_k=req.top_k) if req.use_reranker else candidates[: req.top_k]

    gen_result = generator.generate(req.query, ranked)
    verification = verifier.verify(gen_result.answer, ranked)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    sources = [
        CitationSource(
            chunk_id=r["chunk_id"],
            doc_id=r["doc_id"],
            page_no=r["page_no"],
            section_title=r["section_title"],
            element_type=r["element_type"],
            score=round(float(r["score"]), 4),
            rerank_score=round(float(r["rerank_score"]), 4) if "rerank_score" in r else None,
            excerpt=r["text"][:250],
        )
        for r in ranked
    ]

    return QueryResponse(
        query=req.query,
        answer=gen_result.answer,
        model_used=gen_result.model_used,
        verification=verification,
        latency_ms=latency_ms,
        sources=sources,
    )


@app.post("/ingest")
def ingest_document(req: IngestRequest) -> dict:
    path = Path(req.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")

    parser: DocumentParser = services["parser"]
    chunker: StructureAwareChunker = services["chunker"]
    store: HybridVectorStore = services["store"]

    elements = parser.parse_file(path)
    chunks = chunker.chunk_elements(elements)
    indexed = store.index_chunks(chunks)

    return {
        "status": "indexed",
        "doc_id": path.stem,
        "chunks_indexed": indexed,
        "tables_extracted": sum(1 for c in chunks if c.element_type == "table"),
    }
