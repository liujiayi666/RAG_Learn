# Beijing Attractions Langx App

This is an isolated LangChain and LangGraph reference implementation. It does
not import the handwritten `rag` package or share its Qdrant data.

## Two entrypoints

```text
src/langx_app/
├── chain.py          # LangChain LCEL: dense retrieve -> generate
├── graph.py          # LangGraph state, routing, edges, compile
├── nodes.py          # node implementations: retrieve/grade/rewrite/generate/review
├── references.py     # citation parsing, validation, metadata references
├── parent_store.py   # parent_id -> complete Section lookup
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
- `retrieve` supports explicit child-level and parent-level retrieval modes;
  both use official LangChain retrievers and `DEFAULT_TOP_K` truncation.
- `grade_evidence` calls `ChatOpenAI.with_structured_output(..., method="json_schema")`
  and validates `EvidenceDecision`.
- `evidence_reason` is stored in State and passed to `rewrite_query`, so a retry
  is guided by the missing evidence rather than blindly rephrasing.
- `GRAPH_MAX_REWRITES` bounds the loop.
- `human_review=True` compiles an `interrupt()` node. Local direct invocation
  requires a checkpointer; Studio/Agent Server supplies persistence itself.
  `Command(resume=...)` continues the saved thread.

## Retrieval modes

```dotenv
RETRIEVAL_MODE=parent_document
DENSE_WEIGHT=0.5
BM25_WEIGHT=0.5
```

`DENSE_WEIGHT` and `BM25_WEIGHT` must both be positive and sum to `1.0`.
They configure the weighted RRF passed to `EnsembleRetriever` in both
retrieval modes. `DENSE_WEIGHT=0.4` / `BM25_WEIGHT=0.6` is a valid experiment
override, but it is not assumed to be universally better; evaluate it on the
fixed question set before changing defaults.

### `hybrid_child`

```text
Dense Child + BM25 Child
  -> EnsembleRetriever(id_key="chunk_id", c=RRF_CONSTANT)
  -> Child Documents
  -> ParentStore supplies full parent_content for Citation
```

Advantages:

- BM25 scores at precise child granularity;
- Citation keeps the exact matched `chunk_id`;
- frontend can highlight the exact matched fragment.

### `parent_document` (default)

```text
ParentDocumentRetriever
  -> Dense search retrieves Child from Qdrant
  -> DocStore expands parent_id to full Parent

BM25Retriever
  -> built directly over Parent Sections

Both parent retrievers
  -> EnsembleRetriever(id_key="parent_id", c=RRF_CONSTANT)
  -> Parent Documents
```

This mode uses the official
`langchain_classic.retrievers.ParentDocumentRetriever` and returns parent-level
citations (`citation_scope="parent"`, `chunk_id=null`). The official retriever
does not expose the exact matched child ID; use `hybrid_child` when that detail
is required.

## Structured references

The generated answer still contains inline markers such as `[1]`, while
`references.py` now validates them and builds structured metadata references:

```text
ChatOpenAI answer
  -> extract [n] markers
  -> validate 1 <= n <= len(documents)
  -> build references from documents[n - 1]
```

The final State contains:

```json
{
  "answer": "天坛占地 273 公顷 [1]。",
  "citation_ids": [1],
  "references": [
    {
      "number": 1,
      "document_id": "temple-of-heaven-history",
      "document_revision_id": "...",
      "parent_id": "...",
      "chunk_id": "...",
      "citation_scope": "child",
      "title": "天坛概况与历史沿革",
      "section": "从皇家祭坛到世界文化遗产",
      "source": "https://...",
      "last_verified_at": "2026-12-18",
      "matched_content": "模型实际命中的 Child Chunk",
      "parent_content": "切分前的完整 Section 内容"
    }
  ],
  "citation_warnings": []
}
```

Invalid markers such as `[9]` are removed from the returned answer and recorded
in `citation_warnings`; missing citations produce a warning instead of
fabricating a reference. `ParentStore` keeps the original pre-split Section
content in memory. Human review receives the current answer, references, and
warnings, and references are rebuilt if the reviewer edits the answer.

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

Qdrant collection schema is now:

```text
langchain_attractions_v3
```

It stores `document_id`, `document_revision_id`, `parent_id`,
`document_kind`, `part_index`, and `chunk_id`. The old v1 collection is not used
by the new retrieval modes. `v3` rebuilds the collection with the same
canonical `# title / ## section` header layout as the legacy indexer; `v2`
embedded the splitter's rewritten header whitespace and must not be reused.
BM25 is rebuilt in memory from the repository Catalog at graph construction
time.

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

# LangGraph JSON with structured references
uv run --project apps/langx_app --env-file .env \
  langx-app "天坛占地多少公顷？" --mode graph --json

# Official ParentDocumentRetriever + Parent BM25 mode
uv run --project apps/langx_app --env-file .env \
  langx-app "天坛占地多少公顷？" \
  --mode graph \
  --retrieval-mode parent_document \
  --json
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

Studio/API clients receive the explicit `HumanReviewResponse` JSON Schema from
the `interrupt(..., response_schema=...)` call:

```json
{
  "approved": true
}
```

`approved` is a required Boolean; `answer` is an optional replacement string.
`"approved": "approve"` is rejected by schema validation and leaves the
interrupt resumable. The CLI flags `approve|reject` are converted into this
Boolean object internally.

## Tests

The tests use in-memory fake retrievers, chat models, and graders. They do not
call real embedding or chat APIs:

```bash
cd apps/langx_app
uv run --frozen python -m unittest discover -s tests -v
```

## Ragas evaluation

The evaluation exporter runs the repository's 20-case question bank through
the LangGraph and writes reports compatible with the root project's existing
`scripts/evaluate_ragas.py`.

First check the dataset and selected modes without model calls:

```bash
cd apps/langx_app
uv run --frozen python scripts/evaluate_graph.py --dry-run
```

Generate both mode reports (this calls the embedding, grading, rewrite, and
chat models):

```bash
uv run --env-file ../../.env \
  python scripts/evaluate_graph.py --retrieval-mode both
```

Reports are written to:

```text
apps/langx_app/.qdrant/evaluations/rag_langx_hybrid_child_<run>.json
apps/langx_app/.qdrant/evaluations/rag_langx_parent_document_<run>.json
```

Each report records the retrieval mode, collection name, Top-K, candidate depth,
Dense/BM25 weights, and RRF constant so later comparisons remain reproducible.

Use the root project's Ragas environment for the judge:

```bash
cd /Users/liujiayi/Documents/code/Learn--/Beijing-Attractions-RAG

.venv/bin/python scripts/evaluate_ragas.py \
  apps/langx_app/.qdrant/evaluations/rag_langx_hybrid_child_<run>.json \
  --dry-run

.venv/bin/python scripts/evaluate_ragas.py \
  apps/langx_app/.qdrant/evaluations/rag_langx_parent_document_<run>.json \
  --dry-run

# Real judge calls
.venv/bin/python scripts/evaluate_ragas.py \
  apps/langx_app/.qdrant/evaluations/rag_langx_hybrid_child_<run>.json

.venv/bin/python scripts/evaluate_ragas.py \
  apps/langx_app/.qdrant/evaluations/rag_langx_parent_document_<run>.json
```

The report's `context_text` uses the documents that mode actually exposed to
the generation model: Child Chunks for `hybrid_child`, Parent Sections for
`parent_document`. Ragas scores the 15 answerable cases; refusal behavior on
`q16`–`q20` and citation warnings should be reviewed separately.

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
