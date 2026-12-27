# Project 2: RAG System with an Evaluation Harness

## Goal
Answer questions from a document set with citations, say "I don't know" when the answer is missing, and prove quality with numbers.

## Corpus (proposed)
A few chapters of the PostgreSQL documentation. Public and full of exact terms.

## Stack
| Layer | Choice |
|---|---|
| Language | Python |
| API | FastAPI + Pydantic |
| Database | Neon Postgres + pgvector |
| Keyword search | Postgres full-text search |
| Embeddings | Gemini Embedding API, 768 dimensions |
| Answer model | Groq, OpenRouter as fallback |
| Reranker | Hosted API, only if evals show a need |
| Evals and tests | Own Python script + pytest |
| CI | GitHub Actions |
| Hosting | Vercel |
| Demo UI | Page in AviDev Labs (Next.js) |

## Architecture
- **Ingestion:** load → clean → chunk → embed → store
- **Query:** embed question → vector + keyword search → merge → (rerank) → generate answer with citations

## Plan

### Before week 3
- [ ] Confirm the corpus and check its licence
- [ ] Write 10 questions by hand with their answer passages (2 exact-term, 2 paraphrased, 2 unanswerable, 4 of your choice)

### Week 3: Baseline
- [ ] Set up repo, database and environment variables
- [ ] Ingestion and chunking
- [ ] Vector search and a simple answer endpoint
- [ ] Grow the test set to 40–50 questions
- [ ] Record baseline scores

**Done when:** one command runs the evals and prints a score table.

### Week 4: Hybrid search
- [ ] Add full-text search
- [ ] Merge results with reciprocal rank fusion
- [ ] Compare against the baseline

**Done when:** you can name which questions improved or got worse.

### Week 5: Reranking and citations
- [ ] Test a reranker and measure added delay
- [ ] Return cited answers
- [ ] Refuse when evidence is weak

**Done when:** you have a keep-or-drop decision for the reranker, backed by numbers.

### Week 6: Ship
- [ ] Run tests and evals in GitHub Actions
- [ ] Deploy with rate limits
- [ ] Demo page and README with results

**Done when:** a reviewer can try it and reproduce your scores.

## Metrics
| Metric | What it tells you |
|---|---|
| Recall@5 | Share of relevant passages found in the top 5 |
| MRR | How high the first relevant passage ranks |
| Faithfulness | Whether the answer is supported by the passages |
| Refusal accuracy | Whether it declines unanswerable questions |
| Latency (p95) | How slow the slower requests are |

Set targets after you have the baseline.

## Risks
- **Free-tier rate limits:** cache embeddings, retry with backoff.
- **Changing the embedding model:** requires re-embedding everything.
- **Leaked keys:** keep them server-side and out of Git.
- **Scope creep:** no agents or extra features before week 6 is done.

## Decision log (`DECISIONS.md`)
For each issue: Problem → Measure → Hypothesis → Experiment → Result.
