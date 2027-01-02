# RAG System with an Evaluation Harness

> **Status:** In progress. The features below are planned, not yet complete.

A question-answering system over technical documentation that cites its sources and measures the quality of its answers.

## Purpose
Language models can give confident answers that are wrong or unsupported. This project aims to reduce that risk by answering from real documents, showing where each answer came from and declining when the evidence is missing.

The evaluation harness is the core of the project: changes to retrieval are judged by measured results, not by how a few answers look.

## Planned features
- Answers with citations
- Refusal when the documents do not cover a question
- Vector search, with hybrid search and reranking tested as experiments
- Evaluation of retrieval, faithfulness, refusals and latency
- Automated tests and evaluations in CI
- A public demo

## How it works
1. **Ingest:** load documents, split them into chunks, embed them and store them.
2. **Retrieve:** find the passages most relevant to a question.
3. **Answer:** an LLM writes a response from those passages, with citations.
4. **Evaluate:** a fixed question set scores each version of the system.

## Tech stack
| Area | Tools |
|---|---|
| Backend | Python, FastAPI |
| Database | PostgreSQL (Neon), pgvector |
| Models | Gemini Embeddings, Groq, OpenRouter (fallback) |
| Testing and CI | pytest, GitHub Actions |
| Hosting | Vercel |

The first document set is planned to be selected chapters of the PostgreSQL documentation.

## Run the API locally

Copy `.env.example` to `.env`, set `DATABASE_URL` to your Neon connection string, then run:

```bash
uv run --env-file .env fastapi dev app/api/api.py
```

`GET /health` checks the database with `SELECT 1`; it returns HTTP 503 if `DATABASE_URL` is missing or the database is unavailable. Do not commit `.env`.

## Ingest the PostgreSQL documentation

With `DATABASE_URL` and `GEMINI_API_KEY` set as above, run:

```bash
uv run --env-file .env python -m ingest.pipeline
```

This loads the seven PostgreSQL 19 pages listed in `CORPUS.md`, chunks their cleaned text, and skips matching source/content hashes on sequential reruns. It requests 768-dimensional embeddings from `gemini-embedding-001`, using `RETRIEVAL_DOCUMENT` for stored chunks and `RETRIEVAL_QUERY` for later questions. HTTP 429 responses retry with bounded exponential backoff. A second run updates no chunks already stored with the selected model and makes no embedding API calls. The current database has no unique constraint on `(source, content_hash)`, so run ingestion sequentially; simultaneous runs are not protected against duplicates.

## Results
Not measured yet.

## Limitations
This is a portfolio project. Answers can still be wrong, so check the cited source. It is not intended for high-stakes use.

## Author
Avisha Dilhara
