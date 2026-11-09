import argparse
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams


_AFFILIATION = re.compile(
    r"(department of|division of|university|hospital|institute|medical cent(er|re)|"
    r"school of medicine|corresponding author|e-?mail|\b@\w+\.)",
    re.I,
)


def is_junk_chunk(text):
    """Drop contributor/affiliation blocks that JATS bodies sometimes carry.

    Publisher front matter occasionally survives into the body as a list of
    author affiliations. Those chunks embed as near-matches for any clinical
    question without containing any clinical content, so they crowd out real
    passages. Requiring three distinct markers keeps ordinary clinical prose
    (which may mention one hospital) while removing these lists.
    """
    hits = {m.group(1).lower() for m in _AFFILIATION.finditer(text)}
    return len(hits) >= 3 and len(text) < 4000


def extract_pages(pdf_path):
    import pymupdf

    doc = pymupdf.open(pdf_path)
    pages = []
    for i, page in enumerate(doc):
        text = re.sub(r"\s+", " ", page.get_text()).strip()
        if len(text) > 100:
            pages.append((i + 1, text))
    return pages


def extract_text_file(path):
    """A plain-text article (e.g. CC BY full text from Europe PMC) is one page.

    Large files are split into sequential pseudo-pages so retrieval context and
    citations stay bounded, and the page number is still a real offset into the file.
    """
    raw = re.sub(r"\s+", " ", Path(path).read_text(encoding="utf-8", errors="replace")).strip()
    if not raw:
        return []
    size = 12000
    return [(i + 1, raw[i:i + size]) for i in range(0, len(raw), size)]


def extract_pages_any(path):
    return extract_text_file(path) if path.suffix.lower() == ".txt" else extract_pages(path)


def chunk_pages(pages, size=2000, overlap=200):
    """Chunk each page independently, keeping the real source page on every chunk.

    Pages are never merged, so a chunk's page number is exact rather than inferred.
    """
    chunks = []
    for page_num, text in pages:
        paras = [p.strip() for p in re.split(r"\.\s+", text) if p.strip()]
        buf = ""
        for p in paras:
            piece = p + ". "
            if len(buf) + len(piece) > size and buf:
                chunks.append({"page": page_num, "text": buf.strip()})
                buf = buf[max(0, len(buf) - overlap):] + piece
            else:
                buf += piece
        if buf.strip():
            chunks.append({"page": page_num, "text": buf.strip()})
    chunks = [c for c in chunks if len(c["text"]) >= 200 and not is_junk_chunk(c["text"])]
    for i, c in enumerate(chunks):
        c["chunk_id"] = i
    return chunks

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
    vectors = []
    total = len(texts)
    for i in range(0, total, batch):
        vectors.extend(emb.embed(texts[i:i + batch]))
        done = min(i + batch, total)
        if (i // batch) % 10 == 0 or done == total:
            print(f"  embedded {done}/{total}", flush=True)
    return vectors


def get_client(args):
    return QdrantClient(path=args.qdrant_path)


def point_id(source, page, text):
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}|{page}|{digest}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", nargs="+", default=[], help="one or more PDF/TXT files to index together")
    ap.add_argument("--pdf-dir", default=None, help="recursively index *.pdf and *.txt in this directory (added to --pdf)")
    ap.add_argument("--collection", default="open-guidelines")
    ap.add_argument("--chunk-size", type=int, default=2000)
    ap.add_argument("--overlap", type=int, default=200)
    ap.add_argument("--embedding-model", default="BAAI/bge-small-en-v1.5",
                    help="512-token window, so a 2000-char chunk is embedded in full "
                         "(all-MiniLM-L6-v2 truncates at 256 tokens and silently drops half of it)")
    ap.add_argument("--embedder", default="fastembed", choices=["fastembed", "litellm"])
    ap.add_argument("--qdrant-path", default="./qdrant_data")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--append", action="store_true", help="add to the existing collection instead of recreating it")
    ap.add_argument("--query", default="")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--allow-suspect", action="store_true", help="allow files whose names look like question banks/answer keys")
    args = ap.parse_args()

    files = [Path(p) for p in args.pdf]
    if args.pdf_dir:
        root = Path(args.pdf_dir)
        files += sorted(p for p in root.rglob("*") if p.suffix.lower() in (".pdf", ".txt"))

    # If the corpus came from fetch_open_corpus.py, index only what its manifest
    # vouches for. That keeps unlicensed or unverified files out of the index.
    if args.pdf_dir:
        manifest_path = Path(args.pdf_dir) / "_manifest.json"
        if manifest_path.exists():
            verified = {
                Path(a["path"]).resolve()
                for a in json.loads(manifest_path.read_text(encoding="utf-8")).get("articles", [])
            }
            before = len(files)
            files = [p for p in files if p.resolve() in verified]
            print(f"manifest: {len(files)} of {before} files are CC-BY-verified")

    files = [p for p in files if p.exists()]
    if not files:
        raise SystemExit("no input PDFs found")

    suspect = re.compile(r"(cathsap|accsap|questions|answers)", re.I)
    risky = [p.name for p in files if suspect.search(p.name)]
    if risky and not args.allow_suspect:
        raise SystemExit(f"refusing to index likely question-bank/answer files: {risky} (override with --allow-suspect)")

    all_chunks = []
    sources = {}
    for path in files:
        pages = extract_pages_any(path)
        chunks = chunk_pages(pages, size=args.chunk_size, overlap=args.overlap)
        try:
            name = path.resolve().relative_to(Path(args.pdf_dir).resolve()).as_posix() if args.pdf_dir else path.name
        except ValueError:
            name = path.name
        for c in chunks:
            c["source"] = name
        all_chunks += chunks
        sources[name] = {"pages": len(pages), "chunks": len(chunks)}
        print(f"{name}: {len(pages)} segments, {len(chunks)} chunks")

    print(f"total: {len(all_chunks)} chunks from {len(files)} files")

    vectors = embed_texts([c["text"] for c in all_chunks], args.embedding_model, args.batch_size, args.embedder)
    dim = len(vectors[0])
    print(f"embedding dim: {dim}")

    client = get_client(args)
    existing = {c.name for c in client.get_collections().collections}
    if args.append and args.collection in existing:
        size = client.get_collection(args.collection).config.params.vectors.size
        if size != dim:
            raise SystemExit(f"collection {args.collection} has dim {size}, embeddings give {dim}")
    else:
        if args.collection in existing:
            client.delete_collection(args.collection)
        client.create_collection(args.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))

    points = [
        PointStruct(
            id=point_id(c["source"], c["page"], c["text"]),
            vector=vec,
            payload={
                "text": c["text"],
                "page": c["page"],
                "chunk_id": c["chunk_id"],
                "source": c["source"],
            },
        )
        for c, vec in zip(all_chunks, vectors)
    ]
    client.upsert(collection_name=args.collection, points=points)
    print(f"upserted {len(points)} points to {args.collection}")

    manifest = {
        "collection": args.collection,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "appended": bool(args.append),
        "embedding_model": args.embedding_model,
        "embedder": args.embedder,
        "dim": dim,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "files": sources,
        "total_chunks": len(points),
    }
    manifest_path = Path(args.qdrant_path) / f"manifest_{re.sub(r'[^A-Za-z0-9_.-]', '_', args.collection)}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}")

    if args.query:
        qvec = embed_texts([args.query], args.embedding_model, embedder=args.embedder)[0]
        hits = client.query_points(collection_name=args.collection, query=qvec, limit=args.top_k).points
        for h in hits:
            print(
                f"--- score {h.score:.3f} {h.payload.get('source')} p.{h.payload['page']} "
                f"chunk {h.payload['chunk_id']}"
            )
            print(h.payload["text"][:400])


if __name__ == "__main__":
    main()
