import unittest
from unittest.mock import patch

from app.chunking import DocumentChunk
from app.doc_loader import LoadedDocument
from ingest.pipeline import ingest_documents, main
from ingest.persistence import (
    hash_chunk_content,
    normalize_chunk_content,
    persist_chunks,
)


class _Cursor:
    def __init__(self, rows: list[tuple[str, str]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[str, str]]:
        return self._rows


class _MemoryConnection:
    def __init__(self) -> None:
        self.rows: set[tuple[str, str]] = set()
        self.executed: list[tuple[str, tuple[object, ...]]] = []
        self.inserts: list[tuple[object, ...]] = []

    def execute(self, query: str, params: tuple[object, ...]) -> _Cursor:
        self.executed.append((query, params))
        if query.lstrip().startswith("SELECT"):
            sources = params[0]
            return _Cursor(
                [
                    (source, content_hash)
                    for source, content_hash in self.rows
                    if source in sources
                ]
            )

        self.inserts.append(params)
        source, _, _, content_hash = params
        self.rows.add((source, content_hash))
        return _Cursor([])


class PersistenceTests(unittest.TestCase):
    def test_normalizes_line_endings_and_unicode_before_hashing(self) -> None:
        windows_content = "## Cafe\u0301\r\n\r\nText.\r\n"
        unix_content = "## Café\n\nText."

        self.assertEqual(normalize_chunk_content(windows_content), unix_content)
        self.assertEqual(
            hash_chunk_content(windows_content),
            hash_chunk_content(unix_content),
        )

    def test_second_persistence_run_skips_existing_chunks(self) -> None:
        connection = _MemoryConnection()
        chunks = [
            DocumentChunk("source-a", "Section A", "## Section A\n\nContent one."),
            DocumentChunk("source-a", "Section A", "## Section A\n\nContent two."),
        ]

        first_inserted = persist_chunks(connection, chunks)
        second_inserted = persist_chunks(connection, chunks)

        self.assertEqual(first_inserted, 2)
        self.assertEqual(second_inserted, 0)
        self.assertEqual(len(connection.rows), 2)
        self.assertEqual(len(connection.inserts), 2)

    def test_second_document_ingestion_run_inserts_no_duplicates(self) -> None:
        connection = _MemoryConnection()
        documents = [
            LoadedDocument(
                source="source-a",
                content="## Constraints\n\nConstraints protect table data.",
            )
        ]

        first_run = ingest_documents(connection, documents)
        second_run = ingest_documents(connection, documents)

        self.assertEqual(first_run, (1, 1))
        self.assertEqual(second_run, (1, 0))
        self.assertEqual(len(connection.rows), 1)

    def test_same_content_from_distinct_sources_is_preserved(self) -> None:
        connection = _MemoryConnection()
        chunks = [
            DocumentChunk("source-a", "Section", "## Section\n\nShared text."),
            DocumentChunk("source-b", "Section", "## Section\n\nShared text."),
        ]

        self.assertEqual(persist_chunks(connection, chunks), 2)
        self.assertEqual(len(connection.rows), 2)

    def test_sql_uses_parameters_for_existing_hashes_and_inserted_content(self) -> None:
        connection = _MemoryConnection()
        content = "## Section\n\nText that must be parameterized."
        chunk = DocumentChunk("source-a", "Section", content)

        self.assertEqual(persist_chunks(connection, [chunk]), 1)

        select_query, select_params = connection.executed[0]
        insert_query, insert_params = connection.executed[1]
        self.assertIn("source = ANY(%s)", select_query)
        self.assertEqual(select_params, (["source-a"],))
        self.assertIn("VALUES (%s, %s, %s, %s)", insert_query)
        self.assertEqual(insert_params[:3], ("source-a", "Section", content))
        self.assertNotIn(content, insert_query)

    def test_empty_input_does_not_query_database(self) -> None:
        connection = _MemoryConnection()

        self.assertEqual(persist_chunks(connection, []), 0)
        self.assertEqual(connection.executed, [])

    def test_invalid_chunk_is_rejected_before_database_access(self) -> None:
        connection = _MemoryConnection()

        with self.assertRaisesRegex(ValueError, "content cannot be empty"):
            persist_chunks(connection, [DocumentChunk("source-a", "Section", " \n ")])

        self.assertEqual(connection.executed, [])


class PipelineTests(unittest.TestCase):
    @patch("ingest.pipeline.load_corpus")
    def test_requires_database_url_before_loading_documents(self, load_corpus) -> None:
        with patch.dict("os.environ", {"DATABASE_URL": ""}):
            with self.assertRaisesRegex(RuntimeError, "DATABASE_URL must be set"):
                main()

        load_corpus.assert_not_called()


if __name__ == "__main__":
    unittest.main()
