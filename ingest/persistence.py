import hashlib
import unicodedata
from collections.abc import Iterable

from psycopg import Connection

from app.chunking import DocumentChunk


def normalize_chunk_content(content: str) -> str:
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    return unicodedata.normalize("NFC", normalized).strip()


def hash_chunk_content(content: str) -> str:
    normalized = normalize_chunk_content(content)
    if not normalized:
        raise ValueError("Cannot hash empty chunk content")
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def persist_chunks(
    connection: Connection,
    chunks: Iterable[DocumentChunk],
) -> int:
    chunk_records = list(chunks)
    if not chunk_records:
        return 0

    prepared: list[tuple[str, str, str, str]] = []
    for chunk in chunk_records:
        content = normalize_chunk_content(chunk.content)
        if not chunk.source.strip():
            raise ValueError("Chunk source cannot be empty")
        if not content:
            raise ValueError("Chunk content cannot be empty")
        prepared.append(
            (
                chunk.source,
                chunk.section,
                content,
                hash_chunk_content(content),
            )
        )

    sources = list(dict.fromkeys(source for source, _, _, _ in prepared))
    rows = connection.execute(
        "SELECT source, content_hash FROM chunks WHERE source = ANY(%s)",
        (sources,),
    ).fetchall()
    existing = {
        (source, content_hash)
        for source, content_hash in rows
        if content_hash is not None
    }

    inserted = 0
    for source, section, content, content_hash in prepared:
        identity = (source, content_hash)
        if identity in existing:
            continue

        connection.execute(
            """
            INSERT INTO chunks (source, section, content, content_hash)
            VALUES (%s, %s, %s, %s)
            """,
            (source, section, content, content_hash),
        )
        existing.add(identity)
        inserted += 1

    return inserted
