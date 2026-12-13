import json
import math
import re
import time
from pathlib import Path

from src.retrieval.reranker import CrossEncoderReranker
from src.retrieval.vector_store import HybridVectorStore

EVAL_PATH = Path("data/eval_dataset.json")
RESULTS_PATH = Path("evaluation/benchmark_results.json")


def tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def is_chunk_relevant(chunk: dict, sample: dict) -> bool:
    if chunk["doc_id"] != sample["doc_id"]:
        return False
    gold = sample.get("gold_section_snippet", "")
    if not gold:
        return True
    gold_tokens = tokenize(gold)
    chunk_tokens = tokenize(chunk["text"])
    if not gold_tokens:
        return True
    overlap = len(gold_tokens & chunk_tokens) / min(len(gold_tokens), max(len(chunk_tokens), 1))
    return overlap >= 0.30


def compute_metrics(results: list[dict], sample: dict, k: int = 5) -> tuple[float, float, float]:
    top_k = results[:k]
    hits = [is_chunk_relevant(r, sample) for r in top_k]
    hit = 1.0 if any(hits) else 0.0

    rr = 0.0
    ndcg = 0.0
    for idx, matched in enumerate(hits):
        if matched:
            rr = 1.0 / (idx + 1)
            ndcg = 1.0 / math.log2(idx + 2)
            break
    return hit, rr, ndcg


def evaluate_mode(name: str, samples: list[dict], retrieve_fn, k: int = 5) -> dict:
    hits, rrs, ndcgs, latencies_ms = [], [], [], []

    for sample in samples:
        t0 = time.perf_counter()
        results = retrieve_fn(sample["query"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        hit, rr, ndcg = compute_metrics(results, sample, k=k)
        hits.append(hit)
        rrs.append(rr)
        ndcgs.append(ndcg)
        latencies_ms.append(elapsed_ms)

    latencies_sorted = sorted(latencies_ms)
    p50 = latencies_sorted[len(latencies_sorted) // 2]
    p95 = latencies_sorted[min(int(len(latencies_sorted) * 0.95), len(latencies_sorted) - 1)]

    return {
        "pipeline": name,
        "num_queries": len(samples),
        f"ChunkHit@{k}": round(sum(hits) / len(hits), 4),
        f"MRR@{k}": round(sum(rrs) / len(rrs), 4),
        f"NDCG@{k}": round(sum(ndcgs) / len(ndcgs), 4),
        "p50_latency_ms": round(p50, 1),
        "p95_latency_ms": round(p95, 1),
    }


def main() -> None:
    samples = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    print(f"Loaded {len(samples)} section-level evaluation queries from {EVAL_PATH}\n")

    store = HybridVectorStore(collection_name="rag_documents", storage_path="data/qdrant_db")
    reranker = CrossEncoderReranker()

    # Warm up ONNX models
    _ = reranker.rerank("warmup", store.search_hybrid("warmup", top_k=3), top_k=1)

    dense_metrics = evaluate_mode(
        "1. Dense-Only (BGE-small)",
        samples,
        lambda q: store.search_dense_only(q, top_k=5),
    )

    hybrid_metrics = evaluate_mode(
        "2. Hybrid (Dense + BM25 RRF)",
        samples,
        lambda q: store.search_hybrid(q, top_k=5),
    )

    rerank_metrics = evaluate_mode(
        "3. Hybrid + ONNX Reranker",
        samples,
        lambda q: reranker.rerank(q, store.search_hybrid(q, top_k=15), top_k=5),
    )

    all_results = [dense_metrics, hybrid_metrics, rerank_metrics]
    RESULTS_PATH.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    header = f"{'Pipeline':<32} | {'Hit@5':>7} | {'MRR@5':>7} | {'NDCG@5':>7} | {'p50 (ms)':>8} | {'p95 (ms)':>8}"
    print(header)
    print("-" * len(header))
    for row in all_results:
        print(
            f"{row['pipeline']:<32} | {row['ChunkHit@5']:>7.4f} | {row['MRR@5']:>7.4f} | "
            f"{row['NDCG@5']:>7.4f} | {row['p50_latency_ms']:>8.1f} | {row['p95_latency_ms']:>8.1f}"
        )
    print(f"\nSaved detailed results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
