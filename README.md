# Beijing Attractions LangGraph RAG

This repository keeps the LangChain and LangGraph implementation. The earlier
handwritten RAG line is archived under the Git tag
`archive/handwritten-rag-20261229`.

- [LangGraph incremental indexing](docs/incremental-indexing.md)

## Two entrypoints

```text
src/
├── document/     # 本地扫描、Hash、Registry、变化检测
├── ingestion/    # 文档加载、纯文本 PDF 提取、切分
├── indexing/     # Qdrant Collection 操作、增量同步、Manifest
├── retrieval/    # Dense、BM25、Hybrid、ParentStore
├── workflow/     # LCEL、LangGraph、节点、证据判断、引用、Checkpoint
├── evaluation/   # Graph 评估、Ragas 报告与评委
├── models/       # Chat/Embedding 模型工厂
├── config.py     # 应用配置
├── ids.py        # 稳定 Point ID
└── cli.py        # chain/graph 命令行入口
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
uv sync --extra evaluation
```

Configuration is read from the repository root `.env`.

Local storage:

```text
data/qdrant                   # vector collection
data/registry/documents.json  # indexed local document registry
data/manifests/index_manifest.json # active index build
.langgraph/checkpoints.sqlite # graph checkpoints
```

### Short commands

Common development commands are defined in `pyproject.toml` with `taskipy`:

```bash
uv run task studio           # start LangSmith Studio
uv run task studio-headless  # start Studio without opening a browser
uv run task ingest           # detect changes and sync the fixed Collection
uv run task rebuild          # full rebuild
uv run task evaluate-dry-run # validate the 20-case evaluation dataset
uv run task test             # run the complete test suite
uv run task check            # compile Python sources and tests
```

Use `uv run task --list` to inspect available commands.

Qdrant collection schema is now:

```text
langchain_attractions_v3
```

It stores `document_id`, `document_revision_id`, `parent_id`,
`document_kind`, `part_index`, and `chunk_id`. The old v1 collection is not used
by the new retrieval modes. `v3` uses canonical `# title / ## section` headers;
`v2` embedded rewritten header whitespace and must not be reused.
BM25 is rebuilt in memory from the repository Catalog at graph construction
time.

## Build the local index

Detect local document changes and incrementally update the vector index:

```bash
uv run python scripts/ingest.py
```

Force a full rebuild without reusing previous vectors:

```bash
uv run python scripts/rebuild.py
```

See [local document change detection and incremental indexing](docs/incremental-indexing.md).

PDF files use `pypdf` to extract their native text layer. Scanned or image-only
PDFs are intentionally unsupported in this learning version.

## Run

From the repository root:

```bash
# LangChain LCEL
uv run --env-file .env \
  langx-app "天坛占地多少公顷？" --mode chain

# LangGraph
uv run --env-file .env \
  langx-app "天坛占地多少公顷？" --mode graph

# LangGraph JSON with structured references
uv run --env-file .env \
  langx-app "天坛占地多少公顷？" --mode graph --json

# Official ParentDocumentRetriever + Parent BM25 mode
uv run --env-file .env \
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
uv run --env-file .env \
  langx-app "天坛占地多少公顷？" \
  --mode graph \
  --thread-id review-001 \
  --human-review
```

The process exits after printing the interrupt payload and draft answer. Resume
the same thread from a new process:

```bash
uv run --env-file .env \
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
uv run --frozen python -m unittest discover -s tests -v
```

## Ragas evaluation

The evaluation exporter runs the shared 20-case question bank through the
LangGraph and writes reports compatible with `scripts/evaluate_ragas.py`.

First check the dataset and selected modes without model calls:

```bash
uv run --frozen python scripts/evaluate_graph.py --dry-run
```

Generate both mode reports (this calls the embedding, grading, rewrite, and
chat models):

```bash
uv run --env-file .env \
  python scripts/evaluate_graph.py --retrieval-mode both
```

Reports are written to:

```text
.qdrant/evaluations/rag_langx_hybrid_child_<run>.json
.qdrant/evaluations/rag_langx_parent_document_<run>.json
```

Each report records the retrieval mode, collection name, Top-K, candidate depth,
Dense/BM25 weights, and RRF constant so later comparisons remain reproducible.

Install the evaluation extra, then run the judge:

```bash
uv run --extra evaluation --env-file .env \
  python scripts/evaluate_ragas.py \
  .qdrant/evaluations/rag_langx_hybrid_child_<run>.json \
  --dry-run

uv run --extra evaluation --env-file .env \
  python scripts/evaluate_ragas.py \
  .qdrant/evaluations/rag_langx_parent_document_<run>.json \
  --dry-run

# Real judge calls
uv run --extra evaluation --env-file .env \
  python scripts/evaluate_ragas.py \
  .qdrant/evaluations/rag_langx_hybrid_child_<run>.json

uv run --extra evaluation --env-file .env \
  python scripts/evaluate_ragas.py \
  .qdrant/evaluations/rag_langx_parent_document_<run>.json
```

The report's `context_text` uses the documents that mode actually exposed to
the generation model: Child Chunks for `hybrid_child`, Parent Sections for
`parent_document`. Ragas scores the 15 answerable cases; refusal behavior on
`q16`–`q20` and citation warnings should be reviewed separately.

## Inspect the graph

```bash
uv run --frozen python scripts/show_graph.py
uv run --frozen python scripts/show_graph.py --format mermaid
uv run --frozen python scripts/show_graph.py --human-review --format mermaid
uv run --with grandalf python scripts/show_graph.py --format ascii
```

The default PNG output is `graph.png`. Graph construction is local and does not
call embedding or chat APIs. The default PNG renderer sends only graph node
and edge labels to the Mermaid rendering service.

## Test in LangSmith Studio

The repository includes `langgraph.json` and exports two graphs:

- `langx_rag`: real Qdrant retrieval, model grading/generation, and optional
  human review.
- `langx_rag_test`: deterministic local smoke graph with fixed evidence and
  answer. It does not require Qdrant, Embedding, Chat API, or LangSmith.

Start the local Agent Server from the repository root:

```bash
uv run langgraph dev
```

The command prints the exact Studio URL for your LangSmith region. It is
normally:

```text
https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
```

Choose graph `langx_rag` for real data or `langx_rag_test` for UI/workflow
testing, then send an input State:

```json
{
  "question": "天坛占地多少公顷？",
  "retrieval_query": "天坛占地多少公顷？",
  "retry_count": 0
}
```

Both Studio graphs enter `review_answer`, so they pause for human approval.
Resume from Studio with a boolean payload:

```json
{
  "approved": true
}
```

Studio manages persistence, so the graph factories do not attach a custom
`SqliteSaver`; the server rejects custom checkpointers. Constructing
`langx_rag` opens the local Qdrant collection. `langx_rag_test` constructs no
external clients and always returns `Studio 测试回答 [1]。` after approval.
