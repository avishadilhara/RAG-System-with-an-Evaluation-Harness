import logging
import os

import psycopg
from fastapi import FastAPI, HTTPException

logger = logging.getLogger(__name__)
app = FastAPI()


@app.get("/health")
def health_check() -> dict[str, str]:
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(status_code=503, detail="Database is not configured")

    try:
        with psycopg.connect(database_url, connect_timeout=3) as connection:
            connection.execute("SELECT 1")
    except psycopg.Error as error:
        logger.error("Database health check failed (%s)", type(error).__name__)
        raise HTTPException(status_code=503, detail="Database unavailable") from error

    return {"status": "healthy", "database": "connected"}