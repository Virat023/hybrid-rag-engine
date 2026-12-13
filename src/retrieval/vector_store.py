import uuid

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from src.ingestion.chunker import DocumentChunk


class HybridVectorStore:
    def __init__(
        self,
        collection_name: str = "rag_documents",
        storage_path: str | None = "data/qdrant_db",
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        sparse_model_name: str = "Qdrant/bm25",
    ) -> None:
        self.collection_name = collection_name
        self.client = QdrantClient(path=storage_path) if storage_path else QdrantClient(":memory:")
        self.dense_model = TextEmbedding(model_name=dense_model_name)
        self.sparse_model = SparseTextEmbedding(model_name=sparse_model_name)
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection_name):
            return
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=384,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            },
        )

    def index_chunks(self, chunks: list[DocumentChunk], batch_size: int = 32) -> int:
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        dense_embeddings = list(self.dense_model.embed(texts, batch_size=batch_size))
        sparse_embeddings = list(self.sparse_model.embed(texts, batch_size=batch_size))

        points: list[models.PointStruct] = []
        for chunk, dense_vec, sparse_vec in zip(chunks, dense_embeddings, sparse_embeddings):
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id))
            points.append(
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": dense_vec.tolist(),
                        "sparse": models.SparseVector(
                            indices=sparse_vec.indices.tolist(),
                            values=sparse_vec.values.tolist(),
                        ),
                    },
                    payload=chunk.model_dump(),
                )
            )

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search_hybrid(self, query: str, top_k: int = 10) -> list[dict]:
        dense_q = next(self.dense_model.query_embed(query)).tolist()
        sparse_q = next(self.sparse_model.query_embed(query))

        results = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=dense_q, using="dense", limit=top_k * 2),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_q.indices.tolist(),
                        values=sparse_q.values.tolist(),
                    ),
                    using="sparse",
                    limit=top_k * 2,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return [
            {**point.payload, "score": point.score}
            for point in results.points
            if point.payload is not None
        ]

    def search_dense_only(self, query: str, top_k: int = 10) -> list[dict]:
        dense_q = next(self.dense_model.query_embed(query)).tolist()
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_q,
            using="dense",
            limit=top_k,
            with_payload=True,
        )
        return [
            {**point.payload, "score": point.score}
            for point in results.points
            if point.payload is not None
        ]
