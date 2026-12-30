## 第二十章　代码地图与现场追问

### 模块速查

| 模块 | 主要负责什么 | 面试时怎么说 |
| --- | --- | --- |
| `scanner.py` | 按 Catalog 检查本地文件，计算文件与 Entry Hash，发现 `missing` 和 `unregistered` | Catalog 决定文档身份；磁盘扫描只登记受支持且未登记的文件，不擅自入索引。 |
| `change_detector.py` | 比较扫描结果和 Registry，产生 added、modified、deleted、unchanged | 内容 Hash、路径或 Catalog Entry 任一改变都是修改；缺失文件在当前实现中会按删除处理。 |
| `sync.py` | 组织扫描、检测、加载、数据库更新、Manifest 和 Registry | 无变化短路；变化时先备好向量，再写新 Point、删旧 Point、校验数量并提交清单。 |
| `ingestion/pipeline.py` | 读 Catalog 与文件，按 Markdown 标题生成 Parent，再切带标题上下文的 Child | Parent 是完整 Section；Child 预算约 300 Token，并保留 Parent ID 与溯源 Metadata。 |
| `splitter` 相关代码 | `MarkdownHeaderTextSplitter` 分 Section，`RecursiveCharacterTextSplitter` 切正文 | 一层管语义边界，一层管长度边界；用 `cl100k_base` 计 Token，不把标题预算漏掉。 |
| `ids.py` | 把 `chunk_id` 映射为 UUID5 Point ID | 随机 UUID 不能幂等定位同一 Chunk；本项目的稳定命名空间避免应用改名后误换身份。 |
| `indexing/store.py` | 唯一集中组织 Qdrant 建库、取旧向量、批量 Upsert、Delete、Count、重建与 Manifest | 复用要求 `(chunk_id, page_content 的 SHA-256)` 同时匹配；每批 32 条并 `wait=True`。 |
| `manifest` 相关代码 | 写每次运行清单并原子更新活动清单 | Registry 面向文档与 Chunk 状态，Manifest 面向一次索引发布和统计，两者职责不同。 |
| `retrieval/pipeline.py` | 建 Dense、BM25、两种 Hybrid Retriever，套加权 RRF 和 Top-K | Child 或 Parent 两种模式必须让所有路与 `id_key` 对齐；默认两路权重各 0.5、`c=60`。 |
| `retrieval/pipeline.py` 的 BM25 | 从当前语料重载文档，以 `jieba.cut` 作为预处理器 | BM25 在内存中构建，不持久化在 Qdrant；这也是大规模部署时要替换的扩展点。 |
| `parent_store.py` | 用 `InMemoryStore` 存 Parent，按 `parent_id` 或章节映射查回 | 它在 Graph 构建时从当前 Corpus 填充；不是数据库持久层，缺失时引用会告警。 |
| `workflow/graph.py` | 定义 State、路由、节点、边、循环、可选人工审核与编译 | 图管控制流；默认从 `retrieve` 开始，Grader 后分流，Rewrite 回到 Retrieve。 |
| `workflow/nodes.py` | 实现检索、评分、改写、生成、拒答、审核的局部状态更新 | 节点接收整个 State，只返回自己改变的字段；没有显式 reducer 时后写值覆盖。 |
| `workflow/evidence.py` | 用结构化输出产生 `sufficient` 与 `reason` | Grader 基于证据而非常识判断；空文档不调用模型，直接判不足。 |
| `workflow/prompting.py` | 格式化编号证据并创建回答 Prompt | 系统约束只看证据、把证据当数据、逐事实引用；当前格式化文本不含来源 URL 和日期。 |
| `workflow/references.py` | 抽取、去重、校验 `[n]`，映射到结构化 References | LLM 只产生编号，程序决定来源；形式校验已做，语义支持尚未自动验证。 |
| `evaluation/` | 加载题库、运行 Graph、保存报告、生成 Ragas 输入、打分并提供人工评项 | 当前重点是四项 Ragas 与人工复核；检索 Recall、MRR 仍需补充。 |

### K1. 你的 `sync_local_documents()` 从开始到结束执行了哪些操作？

**参考答案。** 扫描 Catalog 与本地文件，加载 Registry 并做差异检测；从活动 Manifest 判断是否要迁移旧 Collection。无变化且不用迁移就返回 `unchanged`。否则选 added 与 modified 文档，取 modified 的旧 Chunk IDs 和 deleted 的待删 IDs，加载受影响文档。随后打开 Qdrant、创建 Embedding 模型，读取旧向量并复用匹配项，仅编码未匹配 Child；必要时建 Collection，按 32 条分批 Upsert，删除陈旧或已删文档的 Point，并做精确数量校验。成功后才发布 Manifest、写 Registry。

### K2. 如果文档被删除，如何删除 Qdrant 中对应的所有 Chunk？

**参考答案。** Registry 为每个 `doc_id` 保存完整 `chunk_ids`。检测到它不再属于当前成功扫描集合后，同步把这些 `chunk_id` 转为 UUID5 Point ID，放入待删列表；`apply_index_changes` 在写完其他更新后调用 Qdrant Delete，并以 `wait=True` 等待，随后核对个数。成功后 Registry 才移除该文档；若中途失败，旧 Registry 还能提供同一批 ID 供重试。

### K3. 如果文档没有发生变化，如何避免重复调用 Embedding API？

**参考答案。** `detect_changes` 对所有当前文档比较路径、文件 Hash 与 Catalog Entry Hash；若 `has_changes=False` 且无需 Collection 迁移，`sync_local_documents` 会在创建 Embedding 模型前直接返回，因此既不解码也不写入。对于修改文档，仍可逐 Child 复用向量；复用条件是 `chunk_id` 与正文 SHA-256 都命中旧 Point，未命中的才批量调用 Embedding。

### K4. 如果索引构建到一半失败，如何避免旧数据和新数据混在一起？

**参考答案。** 当前只能做到“降低概率并通过重跑收敛”：所需向量先全部生成，数据库按固定 ID 幂等 Upsert，新资产写完再清理旧资产，最后做 Count 并提交 Manifest／Registry；若失败，Registry 往往仍是旧版本，下次能重算同批。若数据库已在某批写入后失败，固定 Collection 可能短时混合新旧，所以更严格的回答是承认它不是事务，生产应建版本化 Collection，验收后原子切别名。

### K5. `build_id`、`document_id`、`chunk_id` 分别有什么意义？

**参考答案。** `build_id` 标识一次索引发布或同步运行，Manifest 中与 `run_id` 当前取同一值；`document_id` 是 Catalog 中的逻辑文档身份；`chunk_id` 标识一个具体 Child，包含文档 ID、章节序号、块序号和完整正文的身份摘要；`parent_id` 则标识文档修订内的 Section。正文变化会产生新 `document_revision_id`，受影响 Child 通常也换身份；当前 Catalog Entry 变化能触发重处理，却不改变只依赖正文的 Revision，这是应主动说明的版本语义缺口。

### K6. `EnsembleRetriever` 是如何融合 Dense 和 BM25 的结果的？

**参考答案。** 它依次取得两路排名列表，对每路从 1 开始遍历，以文档 Metadata 的 `id_key` 聚合：每出现一次累加 `weight/(rank+c)`；同一个 ID 在两路命中就贡献相加，最后按总分降序并去重。当前 `candidate_depth=20`，权重默认各半，`c=60`，融合后由 `limit_top_k` 截到 5。Child 模式 Key 是 `chunk_id`，Parent 模式 Key 是 `parent_id`。

### K7. ParentDocumentRetriever 如何从 Child 找到 Parent？

**参考答案。** Dense 先在 Qdrant 检索 Child，结果携带 `parent_id`；`ParentDocumentRetriever` 用该键去 `docstore` 执行按 ID 查找，返回对应 Parent Document。当前 `docstore` 是 Graph 构建时从 `load_corpus` 填充的 `InMemoryStore`，`id_key="parent_id"`。这个检索器的返回没有精确 Child ID，所以默认 Parent 模式的引用范围是 Parent，`chunk_id=null`。

### K8. `grade_evidence` 如何影响 LangGraph 的执行路径？

**参考答案。** 节点把原问题和当前 documents 交给结构化 `EvidenceGrader`，把 `sufficient` 与 `reason` 写回 State。条件路由在充分时去生成；不充分且 `retry_count < max_rewrites` 时去改写；重试耗尽去固定拒答。改写节点带原因生成新查询并把计数加一，再连回检索。默认最多改写一次，因此循环有明确上界。

### K9. 最终答案中的 `[1]` 是如何找到对应文档内容的？

**参考答案。** `format_documents` 在生成前按返回顺序把第一个 Document 标成 `[1]`，所以模型只是引用局部编号。`build_citation_result` 提取所有编号，校验 `1 ≤ n ≤ len(documents)` 并去重；有效的 `n` 对应 `documents[n-1]`，程序读取它的 Metadata 与正文，并视范围决定是否从 ParentStore 找回 Parent。无效编号从答案中删除并产生警告，不生成虚构来源。

### K10. 你的测试为什么可以不调用真实 LLM 和 Embedding API？

**参考答案。** 代码把 Retriever、Answer Chain、Rewrite Chain、Evidence Grader、ParentStore、Qdrant Client 或 Embedding 模型作为参数注入；测试可以用假对象返回确定决策、文档或向量，再用单元测试验证分支、状态更新、引用与数据库操作。这样可以稳定检查“充分生成、不足改写、耗尽拒答、无效引用清理、增量复用与删除”，而不依赖付费 API 的偶然输出。集成或评估测试则单独验证真实模型，不把两层责任混在一起。

## 第二十一章　面试官的设计挑战

### C1. 为什么不用 Elasticsearch？

**参考答案。** Elasticsearch 的全文检索和过滤成熟，也能通过插件或扩展支持向量，常见于已有 ELK 运维体系和服务化团队。当前数据量小、需本地演示且要直观观察向量与 Payload，Qdrant 加内存 BM25 更轻。若需要复杂词法分析、分布式全文检索和统一运维，应认真比较 Elasticsearch／OpenSearch，而不是因为 RAG 就必须选专用向量库。

### C2. 为什么不用纯 Dense？

**参考答案。** Dense 擅长语义改写，但精确数字、日期、专有名词与罕见缩写可能不如词项匹配稳健，模型也会产生近邻误召回。当前景点问题既问历史含义，也问票价和时间，BM25 是可解释的互补信号。纯 Dense 可以更简单、更少内存，适合先做基线；是否保留混合，要用分题型 Recall 与最终效果证明。

### C3. 为什么不用纯 BM25？

**参考答案。** BM25 依赖词项重合，用户把“紫禁城”问成“故宫”、用概括性语言描述历史观念时，可能召回不足；它也不能自然学习跨词表语义。Dense 能在同一模型空间中比较语义。纯 BM25 的优点是无需 Embedding、透明且便宜，仍然值得作为基线和降级方案，但不应覆盖所有问法。

### C4. 为什么要用 RRF？

**参考答案。** Dense 的 Cosine 与 BM25 分数不可直接比较，RRF 只看各自名次，工程实现简单，适合两路性质不同的 Retriever。它的代价是忽略原始分差，多路共同命中可能压过单路强命中。项目设置明确权重与 `c`，并应通过评估确认是否比单路或归一化后融合更好；不能把“业界常用”当作效果证明。

### C5. 为什么不用 Rerank？

**参考答案。** 当前是学习型本地 MVP，Dense＋BM25＋RRF 已能展示召回互补、降低第二模型依赖和时延；没有可证明的 Rerank 收益数据。Cross-Encoder 通常能提升候选精度，但会增加模型、延迟、显存与运维。后续应先分析 Top-20 中正确项是否常被排后，再用固定集验证收益；如果需要，可从融合 Top-20 中重排取 Top-5。

### C6. 为什么不用 Parent 直接检索？

**参考答案。** 默认 Parent Dense 其实不是直接在长文本上算，而是 `ParentDocumentRetriever` 先检索 Child 再找回 Parent；只有 BM25 直接建在 Parent 上。长 Parent 的一个向量表达多个事实，局部相似度容易被稀释；Child 更精准。反过来，Parent 检索少一次找回且上下文完整，所以项目保留两种模式做取舍，而不是声称一种绝对正确。

### C7. 为什么不用整个文档作为 Chunk？

**参考答案。** 一篇文档通常有历史、布局、参观、文化等多个主题，整篇一个向量会把它们混在一起；搜索“开放时间”可能因为整篇很相关而召回，却仍要在很长上下文里找一行。它还会浪费 Context、增加成本并降低引用定位。整篇直接塞 Prompt 也会触及模型长度，不能替代检索和切分。

### C8. 为什么需要 LangGraph？

**参考答案。** 当前有“判断—改写—重检—拒答”的循环和可选人工暂停，需要共享 State、条件边与 Checkpoint。LangGraph 把这些控制流显式画出来，测试可逐节点替换。如果删除证据门控和重试，只是固定 `retrieve | prompt | generate`，用 LCEL 更简洁；选择图不是因为它高级，而是因为流程确实有状态和分支。

### C9. 为什么需要 Evidence Grader？

**参考答案。** Retriever 的任务是排序“相关候选”，不是证明足以回答。长尾问题时 Dense 总会返回 Top-K，其中可能只有近似主题；若直接让模型回答，它就可能用常识补齐。Grader 检查直接支持、部分事实与时效信息，输出缺口原因，从而触发定向 Rewrite 或拒答。它本身也消耗一次模型调用并可能误判，因此还需评估和可选人工回退。

### C10. 为什么需要 Ragas？

**参考答案。** 人看几个回答能发现明显问题，却很难稳定比较 Chunk 或 Prompt 版本。Ragas 把忠实度、相关性、上下文精度和召回拆成可批量比较的指标，能提供定位线索；它不替代人工和真实用户数据。当前项目只把它放在独立评估阶段，不参与在线回答问题。

### C11. 为什么要做增量更新？

**参考回答。** Embedding 调用有费用和延迟，全量重建也会延长发布停窗；大多数同步周期只有少数文档或少数 Chunk 变化。项目用文件 Hash 避免未变文档解析，再用 Chunk 身份与正文摘要复用旧向量，并用 Registry 精确删旧，既保留可审计性又减少成本。代价是状态更多、失败恢复更复杂，所以必须验证幂等与一致性。

### C12. 为什么不直接删除旧 Collection 再重建？

**参考答案。** 原地删除会使构建期间无索引可用，重建中途失败还会失去旧版本；即使本地方便，也不是可靠在线发布。项目保留 `rebuild_collection_data` 便于嵌入模型升级或排除损坏时获得干净基线，但生产应建新版本 Collection，边建边保留旧版，验收后切别名，失败回滚。增量更新和版本重建解决的是不同场景。

## 附录　最后一周怎么练

### 20 个必会主线

| 自测主题 | 15 秒答法 |
| --- | --- |
| 1 项目架构 | Catalog 与本地文件经增量索引进入 Qdrant；在线检索经证据门控生成或拒答。 |
| 2 RAG 原理 | 检索证据再约束生成，解决知识更新和来源问题，但不自动消灭幻觉。 |
| 3 离线与在线 | 离线建可检索证据；在线为问题取证据并生成，不混淆两者。 |
| 4 Hash 与增量 | 文件 Hash 决定是否重解析；Chunk 身份与正文摘要决定是否复用向量。 |
| 5 Registry 与 Manifest | Registry 存文档与 Chunk 状态；Manifest 存一次发布快照。 |
| 6 Chunk 策略 | 标题定语义边界，递归分句，父级保留上下文，子级精准检索。 |
| 7 Embedding | 同模型编码 Query 与 Child，当前 4096 维，Cosine。 |
| 8 Qdrant | Point 是 Child，ID 稳定，Vector 做相似度，Payload 做正文与溯源。 |
| 9 Dense 与 BM25 | 语义近似对精确词项，两路互补且分数尺度不同。 |
| 10 BM25 | TF 饱和、IDF 稀缺、文档长度归一，中文需分词。 |
| 11 中文分词 | 实际用 `jieba.cut` 过滤空白，不是 `lcut_for_search`，未做 NFKC。 |
| 12 Hybrid | 多路各召回，解决单种相关性信号的盲点。 |
| 13 RRF | `Σ weight/(rank+c)`，排名从 1 开始，按 ID 聚合。 |
| 14 Parent-Child | 小 Child 定位，完整 Parent 恢复上下文。 |
| 15 LCEL | Runnable 管道适合固定链，当前 LCEL 是对照入口。 |
| 16 LangGraph | State 共享，Node 动作，Edge 转场，条件路由控制 Retry。 |
| 17 Grader 与 Rewrite | 直接证据才充分；按缺口改写，次数有限，最终拒答。 |
| 18 Citation | LLM 给序号，程序校验并映射 Revision、Parent、原文片段。 |
| 19 评估 | 检索覆盖与排序看 Recall／MRR，生成和上下文看 Ragas 四项。 |
| 20 故障定位 | 检查当前索引版本，分路看召回，再看融合、Grader、Prompt 与引用。 |

### 讲每个模块都要落到五问

面试时不要只背术语。对任意文件，都按这五问自查：它负责什么；为什么需要；关键函数怎样跑；最薄弱的地方在哪里；数据或需求扩大后怎样调整。能指出真实限制不是减分项，把尚未实现的能力说成已有才最危险。

### 代码答辩底线

能解释一个请求如何穿过 State；能从 `sync_local_documents` 讲到 Qdrant 数量校验；能说明固定 Collection 的方案为什么不是事务；能区分 Registry、Manifest、文档修订号、Parent ID 与 Chunk ID；能打开引用对象指出每项来源；能用固定问题集说清 Retrieval 与 Generation 分别怎样评价。
