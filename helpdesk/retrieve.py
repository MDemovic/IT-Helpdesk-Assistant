import argparse
import json
from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from . import DATA_DIR

DEFAULT_DB_PATH = str(DATA_DIR / "chroma_db")
DEFAULT_COLLECTION = "helpdesk"


def open_collection(db_path, collection_name):
    not_indexed = (
        f"Collection {collection_name!r} at {db_path!r} has not been indexed. "
        "Run python -m helpdesk.index first with the same --db-path and --collection."
    )
    if not (Path(db_path) / "chroma.sqlite3").is_file():
        raise NotFoundError(not_indexed)

    client = chromadb.PersistentClient(path=db_path)
    try:
        collection = client.get_collection(collection_name, embedding_function=DefaultEmbeddingFunction())
    except NotFoundError:
        raise NotFoundError(not_indexed) from None
    if not collection.count():
        raise NotFoundError(not_indexed)
    return collection


def retrieve(collection, question, top_k=3):
    return collection.query(
        query_texts=[question],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )


def main():
    parser = argparse.ArgumentParser(description="Search the indexed helpdesk knowledge base.")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")

    try:
        collection = open_collection(args.db_path, args.collection)
    except NotFoundError as error:
        parser.error(str(error))
    question = input("Question: ").strip()
    if not question:
        return

    matches = retrieve(collection, question, args.top_k)
    for chunk_id, document, metadata, distance in zip(
        matches["ids"][0], matches["documents"][0],
        matches["metadatas"][0], matches["distances"][0],
    ):
        print(f"\n{metadata['title']} [{chunk_id}] (distance: {distance:.4f})")
        print(f"Source: {metadata['path']}")
        for section in json.loads(metadata["sections"]):
            print(f"  {section['heading']} (lines {section['start_line']}-{section['end_line']})")
        print(f"\n{document}")


if __name__ == "__main__":
    main()
