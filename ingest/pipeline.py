import os
from collections.abc import Iterable

import psycopg

from app.chunking import DocumentChunk, chunk_document
from app.doc_loader import LoadedDocument, load_corpus
from ingest.persistence import persist_chunks


def build_chunks(documents: Iterable[LoadedDocument]) -> list[DocumentChunk]:
    return [
        chunk
        for document in documents
        for chunk in chunk_document(document)
    ]


def ingest_documents(
    connection: psycopg.Connection,
    documents: Iterable[LoadedDocument],
) -> tuple[int, int]:
    chunks = build_chunks(documents)
    inserted = persist_chunks(connection, chunks)
    return len(chunks), inserted


def main() -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be set before running ingestion")

    documents = load_corpus()
    chunks = build_chunks(documents)
    with psycopg.connect(database_url, connect_timeout=3) as connection:
        inserted = persist_chunks(connection, chunks)

    print(f"Processed {len(chunks)} chunks; inserted {inserted} new chunks.")


if __name__ == "__main__":
    main()
