import os
from collections.abc import Iterable

import psycopg

from app.chunking import DocumentChunk, chunk_document
from app.doc_loader import LoadedDocument, load_corpus
from ingest.embeddings import (
    EMBEDDING_MODEL,
    EmbeddingClient,
    GeminiEmbeddingClient,
)
from ingest.persistence import (
    chunks_missing_embedding,
    persist_chunks,
    store_chunk_embedding,
)


def build_chunks(documents: Iterable[LoadedDocument]) -> list[DocumentChunk]:
    return [
        chunk
        for document in documents
        for chunk in chunk_document(document)
    ]


def ingest_documents(
    connection: psycopg.Connection,
    documents: Iterable[LoadedDocument],
    embedding_client: EmbeddingClient | None = None,
) -> tuple[int, int]:
    chunks = build_chunks(documents)
    inserted = persist_chunks(connection, chunks)
    if embedding_client is not None:
        embed_missing_chunks(connection, embedding_client)
    return len(chunks), inserted


def embed_missing_chunks(
    connection: psycopg.Connection,
    embedding_client: EmbeddingClient,
) -> int:
    chunks = chunks_missing_embedding(connection, EMBEDDING_MODEL)
    embedded = 0
    for chunk in chunks:
        embedding = embedding_client.embed(
            chunk["content"],
            "RETRIEVAL_DOCUMENT",
        )
        store_chunk_embedding(
            connection,
            chunk["id"],
            embedding,
            EMBEDDING_MODEL,
        )
        embedded += 1
    return embedded


def main() -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL must be set before running ingestion")
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    if not gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY must be set before running ingestion")

    documents = load_corpus()
    chunks = build_chunks(documents)
    embedding_client = GeminiEmbeddingClient(gemini_api_key)
    with psycopg.connect(database_url, connect_timeout=3) as connection:
        inserted = persist_chunks(connection, chunks)
        embedded = embed_missing_chunks(connection, embedding_client)

    print(
        f"Processed {len(chunks)} chunks; inserted {inserted} new chunks; "
        f"embedded {embedded} chunks."
    )


if __name__ == "__main__":
    main()
