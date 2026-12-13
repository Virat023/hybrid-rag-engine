# Hybrid Document Intelligence & RAG Engine

A modular, layout-aware Retrieval-Augmented Generation (RAG) engine built in Python that parses complex multi-column PDFs and tables, indexes dense semantic + sparse BM25 representations in Qdrant, reranks candidates with a quantized ONNX cross-encoder, and verifies citation grounding before serving answers via FastAPI.

## System Architecture

```text
PDF Documents ──► Docling Layout Parser ──► Structure-Aware Chunker (Atomic Tables)
                                                      │
                                      ┌───────────────┴───────────────┐
                                      ▼                               ▼
                            Dense Embeddings                Sparse BM25 Vectors
                         (BAAI/bge-small-en-v1.5)             (Qdrant/bm25 IDF)
                                      └───────────────┬───────────────┘
                                                      ▼
                                       Qdrant Hybrid Store (RRF Fusion)
                                                      │
                                                      ▼ (Top-15 Candidates)
                                     ONNX Cross-Encoder Reranker
                                   (Xenova/ms-marco-MiniLM-L-6-v2)
                                                      │
                                                      ▼ (Top-5 Context)
                                   Citation-Grounded Generator + Verifier
                                                      │
                                                      ▼
                                         FastAPI REST Service (/query)
```

## Retrieval & Latency Benchmarks

Evaluated across 38 section-annotated queries from **Vectara Open RAG Benchmark** (385 indexed chunks, including 15 intact Markdown tables across 5 ArXiv research papers):

| Retrieval Pipeline | Chunk Hit@5 | MRR@5 | NDCG@5 | p50 Latency (ms) | p95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Dense-Only (`BGE-small`)** | 0.9737 | 0.8408 | 0.8738 | 16.9 | 39.2 |
| **2. Hybrid (`Dense + BM25 RRF`)** | 0.9474 | 0.8482 | 0.8728 | 24.8 | 29.9 |
| **3. Hybrid + ONNX Cross-Encoder Rerank** | 0.9474 | **0.8553** | **0.8788** | 1212.3 | 1580.2 |

* **Key Engineering Takeaways:**
  * Combining BM25 sparse lexical matching with dense semantic embeddings and ONNX cross-encoder reranking improved **MRR@5 from 0.8408 to 0.8553** and **NDCG@5 to 0.8788**.
  * Replacing PyTorch `CrossEncoder` inference with quantized ONNX Runtime (`fastembed`) reduced CPU reranking p50 latency by **5.1x** (from `6,226.3 ms` down to `1,212.3 ms`), while hybrid RRF retrieval alone runs in **29.9 ms p95**.

## Quickstart

```bash
# Install dependencies
uv sync

# Download sample ArXiv benchmark PDFs + ground-truth QA dataset
uv run python -m scripts.download_sample_data

# Parse PDFs (layout + table structure) and index into Qdrant
uv run python -m scripts.ingest_corpus

# Run retrieval evaluation benchmark
uv run python -m evaluation.benchmark

# Start the FastAPI server (Swagger UI available at http://127.0.0.1:8000/docs)
uv run uvicorn src.api.main:app --reload
```

## Running Tests

```bash
uv run pytest -v
```
