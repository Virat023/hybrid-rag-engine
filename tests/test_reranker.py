from src.retrieval.reranker import CrossEncoderReranker


def test_cross_encoder_reranker_orders_relevant_first():
    reranker = CrossEncoderReranker()
    candidates = [
        {
            "chunk_id": "c1",
            "text": "The weather in Zurich is mild during spring and autumn.",
            "score": 0.5,
        },
        {
            "chunk_id": "c2",
            "text": "Under partial monotonicity, AT-NT denotes the always-taker-never-taker latent stratum.",
            "score": 0.4,
        },
    ]
    results = reranker.rerank("What does AT-NT denote under partial monotonicity?", candidates, top_k=2)
    assert results[0]["chunk_id"] == "c2"
    assert results[0]["rerank_score"] > results[1]["rerank_score"]
    print(f"\nReranked top hit: {results[0]['chunk_id']} (score: {results[0]['rerank_score']:.4f})")
