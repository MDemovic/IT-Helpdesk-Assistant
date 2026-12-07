import argparse
import json
from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


def main():
    parser = argparse.ArgumentParser(description="Index the helpdesk knowledge base.")
    parser.add_argument("--json-path", type=Path, default="knowledge_base_chunks.json")
    parser.add_argument("--db-path", default="chroma_db")
    parser.add_argument("--collection", default="helpdesk")
    args = parser.parse_args()

    chunks = json.loads(args.json_path.read_text(encoding="utf-8"))
    if not chunks:
        parser.error(f"{args.json_path} contains no chunks")

    embed = DefaultEmbeddingFunction()
    client = chromadb.PersistentClient(path=args.db_path)
    collection = client.get_or_create_collection(args.collection, embedding_function=embed)
    documents = [chunk["content"] for chunk in chunks]
    sources = [chunk["source"] for chunk in chunks]
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=documents,
        embeddings=embed([
            f"{source['title']}\n\n{document}"
            for source, document in zip(sources, documents)
        ]),
        metadatas=[
            {
                "path": source["path"],
                "title": source["title"],
                "sections": json.dumps(source["sections"], ensure_ascii=False),
            }
            for source in sources
        ],
    )

    print(f"Indexed {len(chunks)} chunks in {args.collection!r} at {args.db_path}.")


if __name__ == "__main__":
    main()
