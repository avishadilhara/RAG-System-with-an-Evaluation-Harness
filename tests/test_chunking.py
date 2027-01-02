import re
import unittest

from app.chunking import chunk_document, estimate_token_count
from app.doc_loader import LoadedDocument


class ChunkDocumentTests(unittest.TestCase):
    def test_tracks_heading_hierarchy_and_starts_new_sections(self) -> None:
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content=(
                "# Chapter\n\n"
                "## Constraints\n\n"
                "Constraints protect data.\n\n"
                "### Primary Keys\n\n"
                "Primary keys identify rows.\n\n"
                "## Indexes\n\n"
                "Indexes can improve lookup speed."
            ),
        )

        chunks = chunk_document(document, max_tokens=100)

        self.assertEqual(
            [chunk.section for chunk in chunks],
            [
                "Chapter > Constraints",
                "Chapter > Constraints > Primary Keys",
                "Chapter > Indexes",
            ],
        )
        self.assertIn("## Chapter > Constraints > Primary Keys", chunks[1].content)

    def test_splits_long_prose_and_overlaps_adjacent_chunks(self) -> None:
        words = (
            "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu "
            "xi omicron pi rho sigma tau upsilon"
        ).split()
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content="## Section\n\n" + " ".join(words),
        )

        chunks = chunk_document(document, max_tokens=16, overlap_tokens=4)

        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(estimate_token_count(chunk.content), 16)

        previous_body = chunks[0].content.split("\n\n", 1)[1]
        next_body = chunks[1].content.split("\n\n", 1)[1]
        token_pattern = re.compile(r"\w+|[^\w\s]", re.UNICODE)
        previous_tokens = token_pattern.findall(previous_body)
        next_tokens = token_pattern.findall(next_body)
        self.assertEqual(previous_tokens[-4:], next_tokens[:4])

    def test_prefers_sentence_boundary_for_overlap_when_it_fits(self) -> None:
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content=(
                "## Topic\n\n"
                "One two three four five. "
                "Six seven eight nine ten. "
                "Eleven twelve thirteen fourteen fifteen."
            ),
        )

        chunks = chunk_document(document, max_tokens=18, overlap_tokens=3)

        self.assertEqual(len(chunks), 2)
        next_body = chunks[1].content.split("\n\n", 1)[1]
        self.assertTrue(next_body.startswith("Six seven eight nine ten."))

    def test_keeps_oversized_fenced_code_block_whole(self) -> None:
        code = (
            "```sql\n"
            "CREATE TABLE products (\n"
            "    product_id integer PRIMARY KEY,\n"
            "    product_name text NOT NULL,\n"
            "    product_price numeric NOT NULL\n"
            ");\n"
            "```"
        )
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content=f"## SQL\n\nBefore the example.\n\n{code}\n\nAfter the example.",
        )

        chunks = chunk_document(document, max_tokens=12, overlap_tokens=3)

        code_chunks = [
            chunk for chunk in chunks if "CREATE TABLE products" in chunk.content
        ]
        self.assertEqual(len(code_chunks), 1)
        self.assertIn(code, code_chunks[0].content)
        self.assertGreater(estimate_token_count(code_chunks[0].content), 12)

    def test_does_not_overlap_prose_across_a_code_block(self) -> None:
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content=(
                "## Example\n\n"
                "Before alpha beta gamma delta epsilon.\n\n"
                "```sql\nSELECT 1;\n```\n\n"
                "After zeta eta theta iota kappa."
            ),
        )

        chunks = chunk_document(document, max_tokens=12, overlap_tokens=3)

        after_chunk = next(chunk for chunk in chunks if "After zeta" in chunk.content)
        self.assertNotIn("Before alpha", after_chunk.content)

    def test_does_not_treat_heading_inside_code_as_a_section(self) -> None:
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content="## SQL\n\n```sql\n## Not a heading\nSELECT 1;\n```\n",
        )

        chunks = chunk_document(document)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].section, "SQL")
        self.assertIn("## Not a heading", chunks[0].content)

    def test_preserves_separate_list_items(self) -> None:
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content=(
                "## Serializable\n\n"
                "- First condition for a serialization failure.\n"
                "- Second condition for a serialization failure."
            ),
        )

        chunks = chunk_document(document)

        self.assertEqual(len(chunks), 1)
        self.assertIn(
            "- First condition for a serialization failure.\n\n"
            "- Second condition for a serialization failure.",
            chunks[0].content,
        )

    def test_list_item_at_chunk_boundary_keeps_its_marker(self) -> None:
        document = LoadedDocument(
            source="https://example.test/docs.html",
            content=(
                "## Topic\n\n"
                "- Alpha beta gamma delta epsilon.\n\n"
                "- Zeta eta theta iota kappa."
            ),
        )

        chunks = chunk_document(document, max_tokens=12, overlap_tokens=3)

        self.assertEqual(len(chunks), 2)
        self.assertIn("- Alpha beta gamma delta epsilon.", chunks[0].content)
        self.assertIn("- Zeta eta theta iota kappa.", chunks[1].content)
        self.assertNotIn("Alpha beta", chunks[1].content)

    def test_rejects_invalid_size_settings(self) -> None:
        document = LoadedDocument(
            "https://example.test/docs.html", "## Section\nText."
        )

        with self.assertRaises(ValueError):
            chunk_document(document, max_tokens=0)
        with self.assertRaises(ValueError):
            chunk_document(document, max_tokens=10, overlap_tokens=10)


if __name__ == "__main__":
    unittest.main()
