"""
phase3_vectorize.py
Reads all knowledge from DuckDB, builds searchable text chunks,
and stores them in ChromaDB (local vector store).

Usage:
    python phase3_vectorize.py
    python phase3_vectorize.py --db knowledge.duckdb --store ./vector_store
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import database as db
import chromadb
from chromadb.utils.embedding_functions import FastEmbedEmbeddingFunction

EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # ~40MB ONNX model, runs locally
BATCH_SIZE  = 50


def build_chunks(db_path: str) -> list[dict]:
    """Pull all knowledge from DuckDB and build flat searchable text chunks."""
    chapters = db.get_all_chapters_with_knowledge(db_path)
    chunks   = []

    for ch in chapters:
        ch_id  = ch["id"]
        ch_num = ch["chapter_num"]
        title  = ch["title"] or f"Chapter {ch_num}"
        pfx    = f"ch{ch_num}"

        if ch.get("core_principle"):
            chunks.append({
                "id":   f"{pfx}_principle",
                "text": f"Core idea of '{title}': {ch['core_principle']}",
                "meta": {"chapter_id": ch_id, "chapter_num": ch_num, "title": title, "type": "principle"},
            })

        for i, t in enumerate(ch.get("tactics", [])):
            chunks.append({
                "id":   f"{pfx}_tactic_{i}",
                "text": f"Tactic from '{title}': {t}",
                "meta": {"chapter_id": ch_id, "chapter_num": ch_num, "title": title, "type": "tactic"},
            })

        for i, s in enumerate(ch.get("situations", [])):
            chunks.append({
                "id":   f"{pfx}_when_{i}",
                "text": f"Use '{title}' when: {s}",
                "meta": {"chapter_id": ch_id, "chapter_num": ch_num, "title": title, "type": "application"},
            })

        for i, e in enumerate(ch.get("examples", [])):
            chunks.append({
                "id":   f"{pfx}_ex_{i}",
                "text": f"Example from '{title}': {e}",
                "meta": {"chapter_id": ch_id, "chapter_num": ch_num, "title": title, "type": "example"},
            })

        if ch.get("tags"):
            chunks.append({
                "id":   f"{pfx}_tags",
                "text": f"Topics in '{title}': {', '.join(ch['tags'])}",
                "meta": {"chapter_id": ch_id, "chapter_num": ch_num, "title": title, "type": "tags"},
            })

    return chunks


def run(db_path: str, store_path: str):
    print(f"📦 Setting up embedding model ({EMBED_MODEL})...")
    embed_fn = FastEmbedEmbeddingFunction(model_name=EMBED_MODEL)

    print("🔍 Building chunks from database...")
    chunks = build_chunks(db_path)
    n_ch   = len(set(c["meta"]["chapter_id"] for c in chunks))
    print(f"   {len(chunks)} chunks across {n_ch} chapters")

    chroma = chromadb.PersistentClient(path=store_path)
    try:
        chroma.delete_collection("book_knowledge")
    except Exception:
        pass
    collection = chroma.create_collection("book_knowledge", embedding_function=embed_fn)

    print("🧮 Embedding and storing...")
    for i in range(0, len(chunks), BATCH_SIZE):
        batch = chunks[i:i + BATCH_SIZE]
        collection.add(
            documents=[c["text"]  for c in batch],
            ids      =[c["id"]    for c in batch],
            metadatas=[c["meta"]  for c in batch],
        )
        print(f"   {min(i + BATCH_SIZE, len(chunks))}/{len(chunks)} stored", end="\r")

    print(f"\n✅ Vector store ready at {store_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--db",    default=db.STORE_FILE)
    parser.add_argument("--store", default="./vector_store")
    args = parser.parse_args()
    run(args.db, args.store)
