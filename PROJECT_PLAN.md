# Project 2: RAG with an Evaluation Harness (Task Guide)

## Purpose
Language models can give confident answers that are wrong or unsupported. This project builds a question-answering system that retrieves passages from real documents, cites them, declines when the evidence is missing, and **measures** how well it does each of these.

## Intended impact
**For users**
- Find answers in long documentation without reading every page.
- Check each answer against its source.

**For your career**
- Shows retrieval, API, database, testing and deployment skills in one project.
- Gives you measured decisions to discuss in interviews, such as whether hybrid search or reranking helped.

**Reuse**
- The pipeline and eval harness can be adapted to other document sets, such as manuals or internal policies.

These are goals, not results. Replace them with your measured scores once you have them. A portfolio demo is not ready for high-stakes use.

## How to work
- Do the tasks in order. Finish the "Done when" check before moving on.
- One branch and pull request per task. Describe what changed and why.
- Stuck for 45 minutes? Write down the problem, what you expected, what happened and what you tried. Then ask for help.
- Log each experiment in `DECISIONS.md`: Problem → Measure → Hypothesis → Experiment → Result.

## Stack
Python, FastAPI, Neon Postgres + pgvector, Gemini embeddings, Groq (OpenRouter fallback), pytest, GitHub Actions, Vercel, Next.js demo page.

---

## Task 1: Define "correct"
- [x] Pick a few PostgreSQL documentation chapters (proposed corpus). Record the version and licence.
- [x] Write 10 questions by hand: 2 exact-term, 2 paraphrased, 2 unanswerable, 4 of your choice.
- [x] Save them in `evals/questions.jsonl`:

```json
{"id": "q01", "question": "...", "type": "exact", "source": "page-name#section", "evidence": "sentence copied from the doc"}
```

**Tip:** label the evidence text, not a chunk ID. Chunk IDs change when you change chunking.

**Verification:** The 10 questions are saved with the requested mix: q01-q02 exact-term, q03-q04 paraphrased, q05-q06 unanswerable, and q07-q10 developer-selected. The seven answerable questions' sources and evidence were checked against PostgreSQL 19.0. The three unanswerable questions have no source in the current seven-page corpus. The corpus version and legal notice are recorded in `CORPUS.md`.

**Done when:** you can point to the answer for every answerable question.

## Task 2: Set up the project
- [x] Create folders: `app/`, `ingest/`, `evals/`, `tests/`.
- [x] Add `.env` to `.gitignore` before your first commit. Commit a `.env.example`.
- [x] Create the Neon database and run `CREATE EXTENSION vector;`
- [x] Create a `chunks` table: `id`, `source`, `section`, `content`, `content_hash`, `embedding vector(768)`, `embedding_model`.
- [x] Add a `/health` endpoint.

**Done when:** the app starts and can query the database.

**Verification:** Confirmed the required folders, verified `.env` is ignored and `.env.example` is tracked, inspected the Neon `vector` extension and `chunks` table, and checked that `/health` returned HTTP 200 with the database connected. The health endpoint tests passed.

## Task 3: Ingest and chunk
- [x] Load the pages and remove navigation and footers.
- [x] Split by headings first, then by size. Start near 400 tokens with 50 overlap. This is a starting guess, not a rule.
- [x] Keep code blocks whole.
- [x] Print 20 random chunks and **read them**.

**Done when:** each chunk you read makes sense on its own, and running ingestion twice creates no duplicates.

**Verification:** Read 20 randomly selected chunks. Preserved list-item separation and corrected overlap across code blocks after finding these issues during review. All 24 unit tests pass. In the live database, the first ingestion inserted 122 chunks and the second inserted 0; a follow-up query found 122 rows across the seven corpus sources, with no duplicate `(source, content_hash)` pairs. The current table has no uniqueness constraint on that pair, so simultaneous ingestion runs are not protected against duplicates.

## Task 4: Embed and store
- [x] Check the Gemini embedding model and limits. Use `gemini-embedding-001` for text retrieval; Gemini's available rate limits vary by project and usage tier.
- [x] Request 768 dimensions. Use `RETRIEVAL_DOCUMENT` for chunks and `RETRIEVAL_QUERY` for queries.
- [x] Skip chunks whose hash and model are already stored.
- [x] Retry 429 errors with bounded exponential delays.

**Done when:** all chunks have vectors and a second run makes no API calls.

**Verification:** All 33 unit tests pass, including mocked checks for 768 dimensions, document/query task types, and bounded 429 retries. The live preflight found 122 chunks across seven sources, all needing `gemini-embedding-001` vectors. The first full run embedded 122 chunks and inserted no new chunks. Database checks confirmed 122/122 rows have non-NULL 768-dimensional vectors tagged with `gemini-embedding-001`. A second full run processed 122 chunks, inserted 0, and embedded 0; because the pipeline calls Gemini only for chunks missing the selected model, this run made no embedding API calls. Live calls were sequential; the test suite simulates 429 responses rather than probing the project's live quota. Gemini model and rate-limit documentation: [Embeddings](https://ai.google.dev/gemini-api/docs/embeddings) and [Rate limits](https://ai.google.dev/gemini-api/docs/rate-limits).

## Task 5: Vector search
- [ ] Write `search(question, k=5)` using cosine distance (`<=>`).
- [ ] Run your 10 questions and read the results.
- [ ] Skip the vector index while the data is small; exact search is accurate and fast enough.

**Done when:** you can explain each miss.

## Task 6: Build the eval harness
- [ ] Grow to 40–50 questions. Keep 10 aside and don't tune against them.
- [ ] Count a hit when a returned chunk contains the evidence.
- [ ] Compute Recall@5 and MRR.
- [ ] Save results with the settings used (chunk size, model, k).

**Done when:** `python -m evals.run` prints a baseline table.

## Task 7: Generate cited answers
- [ ] Give the model numbered passages and ask it to cite them.
- [ ] Tell it to answer only from the passages, or say it doesn't know.
- [ ] Check that every citation number exists.
- [ ] Add `POST /ask` with input length limits and timeouts.
- [ ] Score faithfulness and refusals. Check 10 by hand, especially if a model is the judge.

**Done when:** answers have valid sources and unanswerable questions are mostly refused.

## Task 8: Hybrid search
- [ ] Add a `tsvector` column with a GIN index.
- [ ] Merge both result lists with reciprocal rank fusion: score = sum of `1 / (60 + rank)`.
- [ ] Compare with the baseline, question by question.

**Tip:** `websearch_to_tsquery` requires all terms by default, so long questions may return nothing. Check this.

**Done when:** you have decided to keep or drop it, with numbers.

## Task 9: Try a reranker
- [ ] Do this only if the right passage is often retrieved but ranked low.
- [ ] Retrieve 20, rerank, keep 5.
- [ ] Measure the change in MRR and latency.

**Done when:** the decision is logged, even if the answer is "not needed".

## Task 10: Test and automate
- [ ] Unit-test chunking, rank fusion and citation checks, with no real API calls.
- [ ] Run tests in GitHub Actions on each pull request.
- [ ] Run retrieval evals too, and fail if scores drop below your agreed threshold.
- [ ] Store keys in GitHub secrets.

**Done when:** a deliberately broken change fails the pipeline.

## Task 11: Deploy and present
- [ ] Deploy the API to Vercel.
- [ ] Add rate limiting that works across serverless instances, for example a counter in Postgres.
- [ ] Add the demo page to AviDev Labs, calling the API without exposing keys.
- [ ] Write the README: problem, diagram, setup, results table, limitations.
- [ ] Run the 10 held-back questions once and report the score.

**Done when:** someone else can try the demo and follow your README.
