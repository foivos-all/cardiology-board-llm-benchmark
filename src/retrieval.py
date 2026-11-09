"""Retrieval over the open-licence corpus.

Dense-only search with a small general embedding model does poorly on
cardiology questions: a stem like "NSTEMI, diabetic, on ticagrelor" matches on
terms an embedding compresses away. So retrieval is hybrid — BM25 over the
indexed chunks fused with the dense scores by reciprocal rank — and no more
than a couple of chunks are taken from any one article, so the context covers
several sources instead of five paragraphs of the same review.
"""

import math
import re
from collections import Counter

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


def _tokens(text):
    return re.findall(r"[a-z0-9][a-z0-9\-]{1,}", text.lower())


class Retriever:
    def __init__(self, cfg):
        from qdrant_client import QdrantClient

        self.client = QdrantClient(path=cfg.get("qdrant_path", "./qdrant_data"))
        self.collection = cfg.get("collection", "open-guidelines")
        self.model_name = cfg.get("embedding_model", "BAAI/bge-small-en-v1.5")
        self.query_prefix = cfg.get("query_prefix", "")
        self.top_k = int(cfg.get("top_k", 5))
        self.hybrid = bool(cfg.get("hybrid", True))
        self.candidates = int(cfg.get("candidates", 30))
        self.max_per_source = int(cfg.get("max_per_source", 2))
        self.rrf_k = int(cfg.get("rrf_k", 60))

        names = {c.name for c in self.client.get_collections().collections}
        if self.collection not in names:
            raise RuntimeError(
                f"collection '{self.collection}' not found in {cfg.get('qdrant_path', './qdrant_data')}; "
                "build it with scripts/build_rag_index.py"
            )
        if self.hybrid:
            self._build_bm25()

    def _build_bm25(self):
        """Load chunk text once and build an in-memory BM25 index.

        The corpus is a few thousand chunks, so this costs about a second at
        startup and avoids a second stored index.
        """
        points, cursor = [], None
        while True:
            batch, cursor = self.client.scroll(
                collection_name=self.collection,
                limit=1024,
                offset=cursor,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if cursor is None:
                break
        self._docs = []
        self._meta = []
        for p in points:
            payload = p.payload or {}
            self._docs.append(payload.get("text", ""))
            self._meta.append(
                {"source": payload.get("source", ""), "page": payload.get("page"), "chunk_id": payload.get("chunk_id")}
            )
        toks = [_tokens(d) for d in self._docs]
        self._tf = [Counter(t) for t in toks]
        self._len = [len(t) for t in toks]
        self._avg_len = (sum(self._len) / len(self._len)) if self._len else 0.0
        df = Counter()
        for t in toks:
            df.update(set(t))
        n = len(toks)
        self._idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def _bm25(self, query, limit):
        q = [t for t in _tokens(query) if t in self._idf]
        if not q or not self._docs:
            return []
        k1, b = 1.5, 0.75
        scores = []
        for i, tf in enumerate(self._tf):
            norm = k1 * (1 - b + b * self._len[i] / (self._avg_len or 1))
            s = 0.0
            for term in q:
                f = tf.get(term)
                if f:
                    s += self._idf[term] * (f * (k1 + 1)) / (f + norm)
            if s:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [i for _, i in scores[:limit]]

    def _dense(self, question, limit):
        query = f"{self.query_prefix}{question}" if self.query_prefix else question
        hits = self.client.query_points(
            collection_name=self.collection,
            query=list(_embedder(self.model_name).embed([query]))[0],
            limit=limit,
        ).points
        out = []
        for h in hits:
            payload = h.payload or {}
            out.append(
                {
                    "text": payload.get("text", ""),
                    "page": payload.get("page"),
                    "chunk_id": payload.get("chunk_id"),
                    "source": payload.get("source", ""),
                    "score": h.score,
                }
            )
        return out

    def retrieve(self, question, top_k=None):
        k = top_k or self.top_k
        dense = self._dense(question, self.candidates)
        if not self.hybrid:
            return self._diversify(dense, k)

        # Reciprocal rank fusion over the two ranked lists.
        fused = {}
        for rank, hit in enumerate(dense):
            key = (hit["source"], hit["chunk_id"])
            fused.setdefault(key, {"hit": hit, "rrf": 0.0})["rrf"] += 1.0 / (self.rrf_k + rank + 1)
        for rank, idx in enumerate(self._bm25(question, self.candidates)):
            m = self._meta[idx]
            key = (m["source"], m["chunk_id"])
            entry = fused.setdefault(
                key,
                {"hit": {"text": self._docs[idx], **m, "score": 0.0}, "rrf": 0.0},
            )
            entry["rrf"] += 1.0 / (self.rrf_k + rank + 1)

        ranked = sorted(fused.values(), key=lambda e: -e["rrf"])
        for e in ranked:
            e["hit"]["rrf"] = e["rrf"]
        return self._diversify([e["hit"] for e in ranked], k)

    def _diversify(self, hits, k):
        """Cap chunks per source article so the context spans several documents."""
        seen, out = Counter(), []
        for h in hits:
            src = h.get("source") or ""
            if seen[src] >= self.max_per_source:
                continue
            seen[src] += 1
            out.append(h)
            if len(out) == k:
                break
        return out

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass


def format_context(hits):
    """Label every chunk with its source article so provenance survives into the CSV."""
    return "\n\n".join(
        f"[{i + 1}] ({h.get('source') or 'unknown'}) {h['text']}" for i, h in enumerate(hits)
    )
