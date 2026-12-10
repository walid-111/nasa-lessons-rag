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
