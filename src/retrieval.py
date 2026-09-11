_MODEL_CACHE = {}


def _embedder(model_name):
    if model_name not in _MODEL_CACHE:
        from fastembed import TextEmbedding

        try:
            _MODEL_CACHE[model_name] = TextEmbedding(model_name=model_name)
        except ValueError as e:
            raise RuntimeError(
                f"Embedding model cache is corrupt ({e}). Delete %TEMP%/fastembed_cache and retry, "
                "or enable Windows Developer Mode so model files can download correctly."
            )
    return _MODEL_CACHE[model_name]


class Retriever:
    def __init__(self, cfg):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(path=cfg.get("qdrant_path", "./qdrant_data"))
        self.collection = cfg.get("collection", "esc-guidelines")
        self.model_name = cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
        self.top_k = int(cfg.get("top_k", 5))

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass

    def retrieve(self, question, top_k=None):
        hits = self.client.query_points(
            collection_name=self.collection,
            query=list(_embedder(self.model_name).embed([question]))[0],
            limit=top_k or self.top_k,
        ).points
        return [
            {"text": h.payload["text"], "page": h.payload.get("page"), "chunk_id": h.payload.get("chunk_id"), "score": h.score}
            for h in hits
        ]


def format_context(hits):
    return "\n\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits))
