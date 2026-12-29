# 本地文档更新检测与增量索引

> 更新时间：2026-12-29
>
> 当前状态：在固定 Collection 内完成新增、修改、删除和无变化短路。

## 1. 数据布局

```text
knowledge_base/                 # 本地原始文件
├── travel_guides/beijing_museum.pdf
catalog/catalog.yaml            # 文档号、路径、标题、来源等业务 Metadata
data/
├── qdrant/                     # 固定 Collection 的本地数据
├── registry/documents.json     # 已成功入库的文件状态
└── manifests/
    ├── index_manifest.json     # 最近一次成功同步
    └── <run_id>.json           # 每次同步的审计信息
```

固定 Collection 名称为 `langchain_attractions_v4`。普通增量同步不会新建
Collection，只在这一个 Collection 内 Upsert 和 Delete Point。

Catalog 是业务 Metadata 的唯一权威来源。Registry 是运行数据，只记录哪些
文件已经由哪个同步版本处理成功，不反向修改 Catalog。

## 2. 本地文件检测

```text
src/document/
├── scanner.py          # 按 Catalog 扫描并发现未登记文件
├── hasher.py           # 流式计算原始文件 SHA-256
├── registry.py         # 原子读写 documents.json
└── change_detector.py  # added / modified / deleted / unchanged
```

Registry 使用三组信息判断变化：

- `file_sha256`：原始文件字节是否变化；
- `catalog_entry_sha256`：标题、来源、分类等 Metadata 是否变化；
- `relative_path`：文件是否移动或重命名。

`mtime_ns` 只用于诊断，不参与变化判定。`knowledge_base/` 中未写入 Catalog
的文件会进入 `unregistered` 提示，不会绕过 Metadata 校验入库。

## 3. 纯文本 PDF

当前只支持带原生文字层的 PDF：

```text
PdfReader
→ 逐页 extract_text()
→ 合并全部页面文本
→ 交给统一的 Token 切分流程
```

扫描版或纯图片 PDF 没有可复制文字层时会明确报错，不做 OCR。当前学习资料为
两页纯文本《北京博物馆简介合集》，完整原 PDF 保留在 `knowledge_base/`。

## 4. 固定 Collection 内的增量操作

入口：

```bash
uv run python scripts/ingest.py
```

### 新增文档

```text
新文档切分 Chunk
→ 全部调用 Embedding
→ Upsert 到 langchain_attractions_v4
→ 写入 Registry
```

### 修改文档

```text
重新加载并切分被修改文档
→ 从 Collection 读取该文档旧 Chunk 向量
→ 按 (chunk_id, SHA-256(page_content)) 比较
├── 匹配：复用旧向量
└── 未匹配：调用 Embedding
→ Upsert 当前全部 Chunk
→ Delete 旧 Chunk 中已经不存在于新版本的 Point
```

因此文件 Hash 变化只触发重新加载和切分，不直接等于整篇重新编码。

### 删除文档

```text
从 Registry 读取该文档保存的 chunk_ids
→ 转换为稳定 Point ID
→ 从固定 Collection Delete
→ 从 Registry 删除该文档
```

操作顺序为先 Upsert 新 Point，再删除陈旧 Point。Embedding 在数据库修改前
完成，失败时不会写入新数据；数据库操作失败时 Registry 不更新，下次扫描会
再次识别同一批变化。

## 5. 核心代码

- `apply_index_changes()`：Chunk 向量复用、Embedding、Upsert、Delete 和数量校验。
- `sync_local_documents()`：扫描、识别受影响文档、调用数据库更新、发布 Manifest 和 Registry。
- `rebuild_collection_data()`：全量重建时忽略旧向量并重写固定 Collection。
- `publish_index_manifest()`：记录本次复用、编码、写入和删除数量。

## 6. 全量重建

```bash
uv run python scripts/rebuild.py
```

全量重建仍使用 `langchain_attractions_v4`，但忽略旧向量，所有当前 Chunk 都
重新调用 Embedding。适用于更换 Embedding 模型、怀疑向量损坏或需要干净基线。

## 7. 真实验证

当前 Registry 登记了 12 份文档。迁移到固定 Collection 时，从上一版本读取
了 48 个向量并复制到 `langchain_attractions_v4`：

```text
collection: langchain_attractions_v4
reused_chunks: 48
embedded_chunks: 0
upserted_points: 48
deleted_points: 0
```

再次执行：

```text
status: unchanged
unchanged: 12
```

新增两页纯文本 PDF、替换旧 PDF 后：

```text
status: updated
added: beijing-museum-introduction
deleted: beijing-accessible-culture-guide
reused_chunks: 0
embedded_chunks: 8
upserted_points: 8
deleted_points: 25
```

固定 Collection 最终为 56 个 Point，其中新 PDF 占 8 个。再次执行：

```text
status: unchanged
unchanged: 13
```

隔离测试另外覆盖修改、删除、Metadata 变化、未登记文件、失败回滚和全量重建。
测试中的 Qdrant 操作始终针对同一个 Collection 校验 Point 数量。
