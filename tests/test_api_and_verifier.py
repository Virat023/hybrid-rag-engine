from fastapi.testclient import TestClient

from src.api.main import app
from src.generation.verifier import GroundingVerifier


def test_verifier_detects_invalid_citations():
    verifier = GroundingVerifier()
    chunks = [
        {
            "chunk_id": "2405.07102v3_p1_c0",
            "text": "Partial monotonicity identifies local average treatment effects under nested instruments.",
        }
    ]

    valid_report = verifier.verify(
        "Partial monotonicity identifies local average treatment effects [2405.07102v3_p1_c0].",
        chunks,
    )
    assert valid_report.is_grounded is True
    assert valid_report.invalid_citations == []

    hallucinated_report = verifier.verify(
        "Quantum teleportation improves stock returns by 500% [fake_id_999].",
        chunks,
    )
    assert hallucinated_report.is_grounded is False
    assert "fake_id_999" in hallucinated_report.invalid_citations


def test_fastapi_health_and_query():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        resp = client.post(
            "/query",
            json={
                "query": "What are the latent populations under partial monotonicity?",
                "top_k": 3,
                "use_reranker": True,
            },
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["verification"]["is_grounded"] is True
        assert len(data["sources"]) == 3
        print("\nAPI Response Latency (ms):", data["latency_ms"])
        print("Top Cited Source:", data["sources"][0]["chunk_id"])
        print("Verification:", data["verification"])
