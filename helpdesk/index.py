import argparse
import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from . import DATA_DIR
from .retrieve import DEFAULT_COLLECTION, DEFAULT_DB_PATH


def main():
    parser = argparse.ArgumentParser(description="Index the helpdesk knowledge base.")
    parser.add_argument("--json-path", type=Path, default=DATA_DIR / "knowledge_base_chunks.json")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    args = parser.parse_args()

    chunks = json.loads(args.json_path.read_text(encoding="utf-8-sig"))
    if not isinstance(chunks, list):
        parser.error(f"{args.json_path} must contain a complete JSON array of chunks")
    chunk_ids = []
    seen_ids = set()
    for chunk in chunks:
        chunk_id = chunk["id"]
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in seen_ids:
            parser.error("Chunk IDs must be unique non-empty strings")
        chunk_ids.append(chunk_id)
        seen_ids.add(chunk_id)

    embed = DefaultEmbeddingFunction()
    client = chromadb.PersistentClient(path=args.db_path)
    collection = client.get_or_create_collection(args.collection, embedding_function=embed)
    batch_size = client.get_max_batch_size()
    if chunks:
        documents = []
        metadata_rows = []
        embedding_inputs = []
        for chunk in chunks:
            content = chunk["content"]
            source = chunk["source"]
            documents.append(content)
            metadata_rows.append({
                "path": source["path"],
                "title": source["title"],
                "sections": json.dumps(source["sections"], ensure_ascii=False),
            })
            embedding_inputs.append(f"{source['title']}\n\n{content}")

        embeddings = embed(embedding_inputs)
        for offset in range(0, len(chunk_ids), batch_size):
            batch = slice(offset, offset + batch_size)
            collection.upsert(
                ids=chunk_ids[batch],
                documents=documents[batch],
                embeddings=embeddings[batch],
                metadatas=metadata_rows[batch],
            )

    # Prune stale entries only after the new snapshot has been written.
    stored_ids = collection.get(include=[])["ids"]
    stale_ids = sorted(set(stored_ids) - seen_ids)
    for offset in range(0, len(stale_ids), batch_size):
        collection.delete(ids=stale_ids[offset:offset + batch_size])
    print(f"Indexed {len(chunks)} chunks in {args.collection!r} at {args.db_path}. Removed {len(stale_ids)} stale chunks.")


if __name__ == "__main__":
    main()
