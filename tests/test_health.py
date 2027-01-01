import os
import unittest
from unittest.mock import patch

import psycopg
from fastapi.testclient import TestClient

from app.api.api import app


class HealthCheckTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(app)

    @patch("app.api.api.psycopg.connect")
    def test_returns_healthy_when_database_query_succeeds(self, connect) -> None:
        database_url = "postgresql:///test"
        with patch.dict(os.environ, {"DATABASE_URL": database_url}):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"status": "healthy", "database": "connected"},
        )
        connect.assert_called_once_with(database_url, connect_timeout=3)
        connect.return_value.__enter__.return_value.execute.assert_called_once_with(
            "SELECT 1"
        )

    @patch("app.api.api.psycopg.connect")
    def test_returns_503_when_database_url_is_missing(self, connect) -> None:
        with patch.dict(os.environ, {"DATABASE_URL": ""}):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(
            response.json(),
            {"detail": "Database is not configured"},
        )
        connect.assert_not_called()

    @patch("app.api.api.psycopg.connect")
    def test_returns_503_when_database_connection_fails(self, connect) -> None:
        connect.side_effect = psycopg.OperationalError("unavailable")
        with patch.dict(os.environ, {"DATABASE_URL": "postgresql:///test"}):
            response = self.client.get("/health")

        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json(), {"detail": "Database unavailable"})


if __name__ == "__main__":
    unittest.main()
