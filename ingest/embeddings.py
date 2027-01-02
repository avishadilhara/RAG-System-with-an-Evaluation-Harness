import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Literal, Protocol

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768

EmbeddingTaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class EmbeddingClient(Protocol):
    def embed(self, text: str, task_type: EmbeddingTaskType) -> list[float]: ...


class GeminiEmbeddingClient:
    def __init__(
        self,
        api_key: str,
        *,
        model: str = EMBEDDING_MODEL,
        timeout_seconds: float = 30,
        max_attempts: int = 4,
        base_delay_seconds: float = 1,
        opener: Callable[..., object] = urllib.request.urlopen,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Gemini API key cannot be empty")
        if timeout_seconds <= 0:
            raise ValueError("Timeout must be positive")
        if max_attempts < 1:
            raise ValueError("Maximum attempts must be at least 1")
        if base_delay_seconds < 0:
            raise ValueError("Base delay cannot be negative")

        self._api_key = api_key
        self._model = model
        self._timeout_seconds = timeout_seconds
        self._max_attempts = max_attempts
        self._base_delay_seconds = base_delay_seconds
        self._opener = opener
        self._sleeper = sleeper

    def embed(
        self,
        text: str,
        task_type: EmbeddingTaskType,
    ) -> list[float]:
        if not text.strip():
            raise ValueError("Embedding text cannot be empty")

        payload = json.dumps(
            {
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": EMBEDDING_DIMENSIONS,
            }
        ).encode("utf-8")
        url = (
            "https://generativelanguage.googleapis.com/v1beta/"
            f"models/{self._model}:embedContent"
        )

        for attempt in range(self._max_attempts):
            request = urllib.request.Request(
                url,
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self._api_key,
                },
                method="POST",
            )
            try:
                with self._opener(
                    request,
                    timeout=self._timeout_seconds,
                ) as response:
                    body = json.loads(response.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as error:
                if error.code != 429 or attempt == self._max_attempts - 1:
                    raise
                self._sleeper(
                    self._base_delay_seconds * (2**attempt)
                )
        else:
            raise RuntimeError("Gemini embedding request failed")

        try:
            values = body["embedding"]["values"]
        except (KeyError, TypeError) as error:
            raise RuntimeError("Gemini returned a malformed embedding") from error

        if not isinstance(values, list) or len(values) != EMBEDDING_DIMENSIONS:
            raise RuntimeError(
                "Gemini returned an embedding with the wrong dimensions"
            )
        if not all(isinstance(value, (int, float)) for value in values):
            raise RuntimeError("Gemini returned an embedding with invalid values")

        return [float(value) for value in values]
