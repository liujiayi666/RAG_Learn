# Beijing Attractions Langx App

This is an isolated LangChain and LangGraph reference implementation. It does
not import the handwritten `rag` package or share its Qdrant data.

## Two entrypoints

```text
src/langx_app/
├── chain.py          # LangChain LCEL: dense retrieve -> generate
├── graph.py          # LangGraph state, routing, edges, compile
├── nodes.py          # node implementations: retrieve/grade/rewrite/generate/review
├── evidence.py       # structured Pydantic evidence decision
├── retrieval.py      # official dense + BM25 + EnsembleRetriever
├── checkpointing.py  # SQLite checkpoint connection lifecycle
├── studio.py          # graph export for LangSmith Studio
├── prompting.py      # shared answer prompt and evidence formatting
└── cli.py            # selects --mode chain or --mode graph
```

The LCEL chain is kept as a simple fixed pipeline. The LangGraph entrypoint uses
the same models and local Qdrant collection, but adds explicit state, branching,
retry, checkpointing, and optional human review.

## LangGraph workflow

```text
START
  -> retrieve
  -> grade_evidence
       ├── sufficient
       │     -> generate
       │          -> review_answer (optional interrupt)
       │          -> END
       ├── insufficient, retry available
       │     -> rewrite_query
       │     -> retrieve
       └── retry limit reached
             -> refuse
             -> END
```

Important parts:

- `graph.py` owns control flow only: State, router, edges, conditions, and
  compilation.
- `nodes.py` owns the business action of each node; dependencies are injected
  through `RagGraphNodes`.
- `retrieve` uses `QdrantVectorStore` as the dense retriever and
  `langchain_community.retrievers.BM25Retriever` with jieba tokenization.
- `langchain_classic.retrievers.EnsembleRetriever` performs weighted RRF with
  `c=60` and `id_key="chunk_id"`; the result is limited to `DEFAULT_TOP_K`.
- `grade_evidence` calls `ChatOpenAI.with_structured_output(..., method="json_schema")`
  and validates `EvidenceDecision`.
- `evidence_reason` is stored in State and passed to `rewrite_query`, so a retry
  is guided by the missing evidence rather than blindly rephrasing.
- `GRAPH_MAX_REWRITES` bounds the loop.
- `human_review=True` compiles an `interrupt()` node that requires a
  checkpointer. `Command(resume=...)` continues the saved thread.

## Setup

```bash
cd apps/langx_app
uv sync
```

The app reads the repository root `.env` first and can override values with
`apps/langx_app/.env`.

Local storage:

```text
apps/langx_app/.qdrant/data                 # vector collection
apps/langx_app/.langgraph/checkpoints.sqlite # graph checkpoints
```

The persisted Qdrant collection name (`langchain_attractions_v1`) and point-ID
namespace remain unchanged across app renames so the existing index can be
reused without another embedding build. BM25 is rebuilt in memory from the
repository Catalog documents each time the graph is constructed.

## Build the local index

Only run when the source corpus, splitter, embedding model, or collection needs
to be rebuilt:

```bash
cd apps/langx_app
uv run python -m langx_app.build_index
```

This command calls the configured embedding API.

## Run

From the repository root:

```bash
# LangChain LCEL
uv run --project apps/langx_app --env-file .env \
  langx-app "天坛占地多少公顷？" --mode chain

# LangGraph
uv run --project apps/langx_app --env-file .env \
  langx-app "天坛占地多少公顷？" --mode graph
```

Pass `--env-file .env` when LangSmith tracing is enabled because the LangSmith
SDK reads process environment variables.

### Checkpoint and human review

Use a stable `--thread-id` to persist state under `.langgraph/checkpoints.sqlite`:

```bash
uv run --project apps/langx_app --env-file .env \
  langx-app "天坛占地多少公顷？" \
  --mode graph \
  --thread-id review-001 \
  --human-review
```

The process exits after printing the interrupt payload and draft answer. Resume
the same thread from a new process:

```bash
uv run --project apps/langx_app --env-file .env \
  langx-app --mode graph \
  --thread-id review-001 \
  --resume-review approve
```

Use `--resume-review reject` to replace the draft with the rejected-review
message. `--checkpoint-db PATH` overrides the default SQLite path.

## Tests

The tests use in-memory fake retrievers, chat models, and graders. They do not
call real embedding or chat APIs:

```bash
cd apps/langx_app
uv run --frozen python -m unittest discover -s tests -v
```

## Inspect the graph

```bash
cd apps/langx_app
uv run --frozen python scripts/show_graph.py
uv run --frozen python scripts/show_graph.py --format mermaid
uv run --frozen python scripts/show_graph.py --human-review --format mermaid
uv run --with grandalf python scripts/show_graph.py --format ascii
```

The default PNG output is `apps/langx_app/graph.png`. Graph construction is
local and does not call embedding or chat APIs. The default PNG renderer sends
only graph node and edge labels to the Mermaid rendering service.

## Test in LangSmith Studio

The repository includes `langgraph.json` and exports the full graph as
`langx_rag`, including the optional human-review node. Start the local Agent
Server from the app directory:

```bash
cd apps/langx_app
uv run langgraph dev
```

The command prints the exact Studio URL for your LangSmith region. It is
normally:

```text
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

Choose graph `langx_rag` and send an input State:

```json
{
  "question": "天坛占地多少公顷？",
  "retrieval_query": "天坛占地多少公顷？",
  "retry_count": 0
}
```

Studio manages persistence for graphs it runs, so `studio.py` deliberately does
not pass a custom `SqliteSaver`; the server also rejects custom checkpointers.
Constructing the Studio graph opens the local Qdrant collection and may perform
one embedding request to validate collection metadata. No chat model is called
until the graph is executed.
