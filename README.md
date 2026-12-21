# NASA Lessons RAG

Ask a question about an engineering failure and get an answer taken only from the public
[NASA Lessons Learned](https://llis.nasa.gov/), with its sources. When the lessons don't
contain the answer, it says so instead of making one up.

Everything runs locally on a CPU, with open models.

```mermaid
flowchart LR
    Q[Question] --> D[Dense search]
    Q --> B[BM25 search]
    D --> F[Fusion, 20 chunks]
    B --> F
    F --> R[Reranker, 5 chunks]
    R -->|nothing relevant| N[Refusal]
    R --> L[LLM]
    L --> A[Answer with citations]
```

The 2,117 lessons are cut into 5,760 chunks and stored in Qdrant with two vectors each:
`bge-small-en-v1.5` embeddings and BM25. The best candidates are reranked with
`ms-marco-MiniLM-L-6-v2`, then `llama3.2:3b` (Ollama) writes the answer. The web page is
served by FastAPI and the answer is streamed.

## Results

40 test questions, each with its expected lesson, on a 2-core CPU:

| Search | Hit@1 | Hit@5 | Median time |
|---|---|---|---|
| Dense only | 62.5% | 85.0% | 23 ms |
| BM25 only | 67.5% | 92.5% | 33 ms |
| Hybrid | 75.0% | 95.0% | 39 ms |
| Hybrid + reranker | **90.0%** | **97.5%** | 880 ms |

10 more questions have no answer in the lessons, and all 10 are refused. The threshold was
tuned on these same questions, so expect a bit less on new ones.

## Run it

You need [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com/).

```bash
uv sync
ollama pull llama3.2:3b
uv run python -m nasa_rag.ingest    # download and clean the lessons
uv run python -m nasa_rag.index     # build the index, a few minutes
uv run uvicorn nasa_rag.api:app     # open http://localhost:8000
```

Only one program can open the local index at a time, so stop the server before running
`index` again.

To use another LLM, copy `.env.example` to `.env` and change the URL and the model. Any
OpenAI-compatible API works.

## Deploy it

Docker Compose starts the app, a Qdrant server and Ollama:

```bash
docker compose up -d --build
docker compose exec ollama ollama pull llama3.2:3b
docker compose run --rm app python -m nasa_rag.ingest
docker compose run --rm app python -m nasa_rag.index
```

The app has no HTTPS and no rate limiting, so put a reverse proxy in front of it before
opening it to the public.

## Evaluate it

```bash
uv run python -m nasa_rag.evaluate            # search and refusal
uv run python -m nasa_rag.evaluate --answers  # also checks the LLM citations
```

The questions are in `eval/questions.jsonl` and the report goes to `eval/results.md`.

## Limits

The test set is small, English only, and each question is independent (no conversation
memory). A small local LLM can still misread a source, which is why the sources are always
shown.

The lessons come from an [unofficial copy](https://github.com/Oht8wooWi8yait9n/llis) of the
public NASA database, and each source links to the official page. This project is not
affiliated with NASA.
