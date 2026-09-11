import argparse
import re
import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


def extract_pages(pdf_path):
    import pymupdf

    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = page.get_text()
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 100:
            pages.append((i + 1, text))
    return pages


def chunk_pages(pages, size=2000, overlap=200):
    chunks = []
    for page_num, text in pages:
        paras = [p.strip() for p in re.split(r"\.\s+", text) if p.strip()]
        buf = ""
        for p in paras:
            piece = p + ". "
            if len(buf) + len(piece) > size and buf:
                chunks.append(buf.strip())
                buf = buf[max(0, len(buf) - overlap):] + piece
            else:
                buf += piece
        if buf.strip():
            chunks.append(buf.strip())
    out = []
    for idx, c in enumerate(chunks):
        src_page = pages[min(idx * len(pages) // max(1, len(chunks)), len(pages) - 1)][0]
        out.append({"chunk_id": idx, "page": src_page, "text": c})
    return out


_EMB_CACHE = {}


def embed_texts(texts, model, batch=64, embedder="fastembed"):
    if embedder == "litellm":
        import litellm

        vectors = []
        for i in range(0, len(texts), batch):
            resp = litellm.embedding(model=model, input=texts[i:i + batch])
            vectors.extend([d["embedding"] for d in resp.data])
        return vectors
    from fastembed import TextEmbedding

    if model not in _EMB_CACHE:
        _EMB_CACHE[model] = TextEmbedding(model_name=model)
    emb = _EMB_CACHE[model]
    return list(emb.embed(texts))


def get_client(args):
    return QdrantClient(path=args.qdrant_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="questions.pdf")
    ap.add_argument("--collection", default="esc-guidelines")
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--embedder", default="fastembed", choices=["fastembed", "litellm"])
    ap.add_argument("--qdrant-path", default="./qdrant_data")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--recreate", action="store_true", default=True)
    ap.add_argument("--query", default="")
    ap.add_argument("--top-k", type=int, default=5)
    args = ap.parse_args()

    pages = extract_pages(args.pdf)
    chunks = chunk_pages(pages, size=args.chunk_size, overlap=args.overlap)
    print(f"pages: {len(pages)}, chunks: {len(chunks)}")

    vectors = embed_texts([c["text"] for c in chunks], args.embedding_model, args.batch_size, args.embedder)
    dim = len(vectors[0])
    print(f"embedding dim: {dim}")

    client = get_client(args)
    if args.recreate:
        try:
            client.delete_collection(args.collection)
        except Exception:
            pass
        client.create_collection(args.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vec,
            payload={"text": c["text"], "page": c["page"], "chunk_id": c["chunk_id"], "source": args.pdf},
        )
        for c, vec in zip(chunks, vectors)
    ]
    client.upsert(collection_name=args.collection, points=points)
    print(f"upserted {len(points)} points to {args.collection}")

    if args.query:
        qvec = embed_texts([args.query], args.embedding_model, embedder=args.embedder)[0]
        hits = client.query_points(collection_name=args.collection, query=qvec, limit=args.top_k).points
        for h in hits:
            print(f"--- score {h.score:.3f} page {h.payload['page']} chunk {h.payload['chunk_id']}")
            print(h.payload["text"][:400])


if __name__ == "__main__":
    main()
