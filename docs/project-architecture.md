# 北京景点 RAG 项目结构与执行路线

这份文档对应当前代码，用于按图阅读代码和面试讲解。

## 1. 系统全图

```mermaid
flowchart LR
    subgraph OFFLINE["离线：本地文档 → 可检索证据"]
        CAT["Catalog<br/>文档身份与 Metadata"]
        FILE["本地文件<br/>Markdown / 纯文本 PDF"]
        SCAN["scanner + hasher<br/>扫描文件并计算 Hash"]
        REG["Registry<br/>已处理文件状态"]
        DIFF{"文档有变化？"}
        LOAD["Loader + Splitter<br/>受影响文件 → Parent / Child"]
        MATCH{"Chunk 有旧向量？"}
        REUSE["复用旧向量"]
        EMBED["调用 Embedding"]
        QDRANT["固定 Collection<br/>langchain_attractions_v4"]
        MANIFEST["index_manifest.json<br/>最近一次成功同步"]

        CAT --> SCAN
        FILE --> SCAN
        REG --> DIFF
        SCAN --> DIFF
        DIFF -- "无变化" --> NOOP["结束：unchanged<br/>不访问 Qdrant"]
        DIFF -- "added / modified / deleted" --> LOAD
        LOAD --> MATCH
        MATCH -- "命中" --> REUSE
        MATCH -- "未命中" --> EMBED
        REUSE --> QDRANT
        EMBED --> QDRANT
        QDRANT --> MANIFEST
        MANIFEST --> REG
    end

    subgraph ONLINE["在线：问题 → 有证据的回答"]
        USER["用户问题"]
        RETRIEVE["Hybrid Retriever<br/>Dense + BM25 → RRF"]
        GRADE["Evidence Grader<br/>sufficient + reason"]
        ROUTE{"证据充分？"}
        GENERATE["Generate<br/>Context → LLM → [n]"]
        REFERENCE["build_citation_result<br/>[n] → References"]
        REFUSE["Refuse<br/>资料不足"]

        USER --> RETRIEVE
        QDRANT --> RETRIEVE
        RETRIEVE --> GRADE
        GRADE --> ROUTE
        ROUTE -- "是" --> GENERATE
        GENERATE --> REFERENCE
        ROUTE -- "否，且可重试" --> REWRITE["改写查询<br/>retry_count + 1"] --> RETRIEVE
        ROUTE -- "否，重试耗尽" --> REFUSE
    end
```

关键交接物：

- `Catalog` 是业务 Metadata 的唯一权威来源；
- `Registry` 记录哪些文件已经处理成功；
- `Qdrant` 是唯一被在线检索读取的向量与 Payload 快照；
- `Manifest` 记录最近一次数据库操作，不参与回答生成。

## 2. 离线增量更新流程

```mermaid
flowchart TD
    START["scripts/ingest.py"]
    SCAN["scan_local_documents()<br/>文件 SHA-256 + Catalog Entry Hash"]
    REGISTRY["load_registry()"]
    DIFF["detect_changes()"]
    HAS{"added / modified / deleted？"}
    UNCHANGED["返回 unchanged"]
    SELECT["取 added + modified 文档<br/>modified 从 Registry 取旧 chunk_ids<br/>deleted 取全部旧 chunk_ids"]
    LOAD["load_documents(doc_ids=受影响文档)<br/>Markdown 标题切分 / PDF 原生文本切分"]
    OLD["apply_index_changes()<br/>从固定 Collection 读取旧向量"]
    COMPARE["按 (chunk_id, 正文 SHA-256) 比较"]
    REUSE["命中：复用向量"]
    EMBED["未命中：只编码变化 Chunk"]
    WRITE["Upsert 当前 Points<br/>每批最多 32 个"]
    DELETE["Delete 陈旧 Chunk 与已删除文档"]
    COUNT{"Point 数量符合预期？"}
    PUBLISH["publish_index_manifest()"]
    REGISTRY2["成功后才更新 documents.json"]

    START --> SCAN --> REGISTRY --> DIFF --> HAS
    HAS -- "否" --> UNCHANGED
    HAS -- "是" --> SELECT --> LOAD --> OLD --> COMPARE
    COMPARE --> REUSE --> WRITE
    COMPARE --> EMBED --> WRITE
    WRITE --> DELETE --> COUNT
    COUNT -- "是" --> PUBLISH --> REGISTRY2
    COUNT -- "否" --> ERROR["报错；Registry 不更新<br/>下次可重试"]
```

文件 Hash 只决定“要不要重新切分这篇文档”。重新切分后，仍未变化的 Chunk
继续复用向量；只有未命中旧向量的 Chunk 才调用 Embedding。

## 3. 在线 LangGraph 状态流

```mermaid
flowchart TD
    START((START))
    RETRIEVE["retrieve<br/>写入 documents / retrieval_mode"]
    GRADE["grade_evidence<br/>写入 evidence_sufficient / evidence_reason"]
    ROUTE{"evidence_sufficient？"}
    REWRITE["rewrite_query<br/>利用 evidence_reason 改写<br/>retry_count + 1"]
    GENERATE["generate<br/>编号 Context → LLM → answer"]
    REFERENCE["build_citation_result<br/>校验引用、生成 References"]
    REVIEW["review_answer<br/>可选 interrupt()"]
    END1((END))
    REFUSE["refuse<br/>固定拒答"]

    START --> RETRIEVE --> GRADE --> ROUTE
    ROUTE -- "true" --> GENERATE --> REFERENCE
    REFERENCE --> REVIEW --> END1
    ROUTE -- "false 且 retry_count < max" --> REWRITE --> RETRIEVE
    ROUTE -- "false 且重试耗尽" --> REFUSE --> END1
```

主 State：

```text
question
retrieval_query
retry_count
documents
evidence_sufficient
evidence_reason
answer
references
citation_ids
citation_warnings
human_approved
retrieval_mode
```

## 4. 两种 Retrieval 模式

```text
hybrid_child
  Dense Child ─┐
               ├→ EnsembleRetriever(id_key=chunk_id) → Top-K Child
  BM25 Child ──┘
  Citation scope = child；ParentStore 补全 parent_content

parent_document
  ParentDocumentRetriever(Dense Child → Parent) ─┐
                                                  ├→ Ensemble(id_key=parent_id)
  BM25 over Parents ─────────────────────────────┘
  Citation scope = parent；chunk_id = null
```

当前评估测试集固定使用 `hybrid_child`；`parent_document` 保留为运行模式，
但不进入测试集对照。

## 5. 代码结构

```text
src/
├── document/
│   ├── scanner.py          # 扫描 Catalog 文件、missing / unregistered
│   ├── hasher.py           # 文件 SHA-256
│   ├── registry.py         # documents.json 原子读写
│   └── change_detector.py  # added / modified / deleted
├── ingestion/
│   ├── pipeline.py         # Catalog → Parent / Child
│   └── pdf.py              # 纯文本 PDF → 原生文字
├── indexing/
│   ├── store.py            # 唯一直接操作 Qdrant 的模块
│   └── sync.py             # 变化检测 → 数据更新 → Manifest / Registry
├── retrieval/
│   ├── pipeline.py         # Dense / BM25 / Hybrid / ParentDocument
│   └── parent_store.py     # Child → Parent 查找
├── workflow/
│   ├── graph.py            # State、Node、Edge、编译
│   ├── nodes.py            # retrieve / grade / rewrite / generate / refuse / review
│   ├── evidence.py         # 结构化证据判断
│   ├── references.py       # Citation 校验与映射
│   ├── chain.py            # LCEL 固定对照链路
│   ├── checkpointing.py    # SQLite Checkpoint
│   └── studio.py           # Studio 正式图
├── evaluation/
│   ├── pipeline.py         # 20 题 Graph 报告
│   ├── cases.py            # 报告 → Ragas 样本
│   └── ragas.py            # 四项指标评委
├── models/                 # Chat / Embedding 工厂
├── config.py
├── ids.py
└── cli.py
```

## 6. 按代码阅读顺序

```text
离线：
scripts/ingest.py
→ src/indexing/sync.py::sync_local_documents
→ src/document/scanner.py / change_detector.py
→ src/ingestion/pipeline.py::load_documents
→ src/indexing/store.py::apply_index_changes
→ Manifest + Registry

在线：
src/cli.py::main
→ src/workflow/graph.py::create_rag_graph
→ src/workflow/nodes.py
→ src/retrieval/pipeline.py
→ src/workflow/evidence.py
→ src/workflow/references.py
```

对应测试：

- `tests/test_document_sync.py`：新增、修改、删除、失败回滚、全量重建；
- `tests/test_indexing.py`：固定 Collection 内 Upsert / Delete 与向量复用；
- `tests/test_graph.py`：充分生成、重试、拒答、人工审核；
- `tests/test_references.py`：有效、无效和缺失引用；
- `tests/test_studio.py`：正式与测试 Studio Graph。

## 7. 面试时的关键取舍

- 固定 Collection 让增量 Upsert/Delete 更直观；失败依靠 Registry 不提交和幂等重试收敛。
- 当前不是数据库事务：Upsert 与 Delete 不是原子操作，生产环境可升级为版本化 Collection + 别名切换。
- 本地 Qdrant 使用文件锁，Studio、ingest 和评估必须串行；并发服务应改用 Qdrant Server。
- LangGraph 的价值是证据判断、条件重试、拒答和人工审核；固定链路用 LCEL 更简单。
- Citation 由程序将 `[n]` 映射回检索证据；LLM 只生成标记，不生成来源。
- 当前 PDF 只支持原生文本层；扫描版 PDF、OCR、图片 Citation 和精确 Page BBox 尚未进入主线。
