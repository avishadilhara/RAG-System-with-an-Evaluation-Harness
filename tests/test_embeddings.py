import io
import json
import urllib.error
import unittest
from unittest.mock import patch

from ingest.embeddings import (
    EMBEDDING_DIMENSIONS,
    EMBEDDING_MODEL,
    GeminiEmbeddingClient,
)


class _Response:
    def __init__(self, payload: dict[str, object]) -> None:
        self._payload = payload

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps(self._payload).encode("utf-8")


class GeminiEmbeddingClientTests(unittest.TestCase):
    def test_request_uses_document_task_type_and_768_dimensions(self) -> None:
        seen_request = None

        def opener(request: object, **kwargs: object) -> _Response:
            nonlocal seen_request
            seen_request = request
            return _Response(
                {"embedding": {"values": [0.1] * EMBEDDING_DIMENSIONS}}
            )

        client = GeminiEmbeddingClient("test-key", opener=opener)

        values = client.embed("Chunk text", "RETRIEVAL_DOCUMENT")

        self.assertEqual(len(values), EMBEDDING_DIMENSIONS)
        request = seen_request
        self.assertIsNotNone(request)
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], f"models/{EMBEDDING_MODEL}")
        self.assertEqual(payload["taskType"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(payload["outputDimensionality"], EMBEDDING_DIMENSIONS)
        self.assertEqual(payload["content"]["parts"][0]["text"], "Chunk text")
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")

    def test_query_uses_retrieval_query_task_type(self) -> None:
        requests: list[object] = []

        def opener(request: object, **kwargs: object) -> _Response:
            requests.append(request)
            return _Response(
                {"embedding": {"values": [0.1] * EMBEDDING_DIMENSIONS}}
            )

        client = GeminiEmbeddingClient("test-key", opener=opener)
        client.embed("Question text", "RETRIEVAL_QUERY")

        payload = json.loads(requests[0].data.decode("utf-8"))
        self.assertEqual(payload["taskType"], "RETRIEVAL_QUERY")

    def test_retries_429_with_increasing_delays(self) -> None:
        calls = 0
        delays: list[float] = []

        def opener(request: object, **kwargs: object) -> _Response:
            nonlocal calls
            calls += 1
            if calls < 3:
                raise urllib.error.HTTPError(
                    "https://example.test",
                    429,
                    "Too Many Requests",
                    {},
                    io.BytesIO(),
                )
            return _Response(
                {"embedding": {"values": [0.2] * EMBEDDING_DIMENSIONS}}
            )

        client = GeminiEmbeddingClient(
            "test-key",
            opener=opener,
            base_delay_seconds=1,
            sleeper=delays.append,
        )

        values = client.embed("Retry text", "RETRIEVAL_DOCUMENT")

        self.assertEqual(len(values), EMBEDDING_DIMENSIONS)
        self.assertEqual(calls, 3)
        self.assertEqual(delays, [1.0, 2.0])

    def test_exhausted_429_raises_after_max_attempts(self) -> None:
        calls = 0

        def opener(request: object, **kwargs: object) -> _Response:
            nonlocal calls
            calls += 1
            raise urllib.error.HTTPError(
                "https://example.test",
                429,
                "Too Many Requests",
                {},
                io.BytesIO(),
            )

        client = GeminiEmbeddingClient(
            "test-key",
            opener=opener,
            max_attempts=3,
            sleeper=lambda delay: None,
        )

        with self.assertRaises(urllib.error.HTTPError):
            client.embed("Retry text", "RETRIEVAL_DOCUMENT")

        self.assertEqual(calls, 3)

    def test_rejects_wrong_embedding_dimensions(self) -> None:
        client = GeminiEmbeddingClient(
            "test-key",
            opener=lambda request, **kwargs: _Response(
                {"embedding": {"values": [0.1] * 128}}
            ),
        )

        with self.assertRaisesRegex(RuntimeError, "wrong dimensions"):
            client.embed("Chunk text", "RETRIEVAL_DOCUMENT")


if __name__ == "__main__":
    unittest.main()
