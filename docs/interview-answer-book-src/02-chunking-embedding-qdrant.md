## 第五章　Chunk 切分

### 42. 为什么 RAG 需要 Chunk？

**参考回答。** 一篇文档往往同时包含多个主题，整篇编码会稀释局部语义，也会超过模型上下文或把不相关段落一起送给 LLM。切 Chunk 是为了让检索单位更聚焦、向量表达更纯、上下文更可控。Chunk 又不能太碎，否则答案所需的背景会被切断。因此切分是在“定位精度”和“语义完整性”之间做权衡。

### 43. Chunk 切分的粒度应该如何选择？

**参考回答。** 应根据问题粒度和资料结构选择：具体数字、日期适合较小的块，制度解释和跨段推理需要较完整的 Section；标题、表格和问答对最好保持在一起。方法上先确定 Parent 的语义边界，再在内部切 Child，最后用 Recall、MRR、Faithfulness 和实际上下文长度评估。当前 Child 目标为最多约 300 个 `cl100k_base` Token，Overlap 至多 40，正式上线应通过固定问题集校准。

### 44. Chunk Size 和 Chunk Overlap 分别是什么？

**参考回答。** Chunk Size 是单个块的大小预算，可按字符或 Token 计；Overlap 是相邻块重复保留的尾部长度，用于降低边界切断答案的风险。本项目对有标题的 Child 先扣除规范化标题的 Token，再把正文的 `chunk_size` 设为剩余预算，使“标题加正文”总计不超过 300；Overlap 取最多 40，并受可用预算限制。

### 45. Chunk 越大越好吗？越小越好吗？

**参考回答。** 都不是。Chunk 大，背景更完整，但一个向量会混合多个主题，召回更模糊，Prompt 更贵且噪声更多；Chunk 小，定位更准，但容易缺条件、指代和上下文，也会增加存储与候选数量。当前项目用“小 Child 检索、大 Parent 补全”缓解这个冲突，但 Parent 过大仍会引入噪声和成本。

### 46. 什么是固定长度切分？

**参考回答。** 固定长度按字符或 Token 数机械截断文本，相邻块可设置重叠。它实现简单、长度可预测，适合没有明显结构的文本和快速基线；缺点是可能在段落、句子或标题中间断开，忽略语义边界。本项目不是纯固定长度：先按 Markdown 标题得到 Parent，再用 `RecursiveCharacterTextSplitter` 按递归分隔策略把正文限制在 Token 预算内。

### 47. 什么是 Recursive Character Text Splitter？

**参考回答。** 它按一组从大到小的分隔符递归尝试切分，通常优先保留段落、换行和句子，只有某段仍超过预算时才用更小单位，最后用 Overlap 拼接相邻窗口。`RecursiveCharacterTextSplitter.from_tiktoken_encoder` 让预算按 Token 而非字符计算。递归分隔并不保证知道标题语义，所以本项目先做 Markdown 标题切分，再对正文用递归切分。

### 48. 什么是 Markdown Header Text Splitter？

**参考回答。** 它识别 Markdown 的 `#`、`##` 等标题，把标题下的正文组织成带标题 Metadata 的文档片段。本项目只配置 `# → h1` 和 `## → h2`，得到以二级章节为主体的 Section；随后去掉原分隔标题并重新构造统一标题上下文。它适合文档自身结构清晰的资料，但要求标题层级一致，复杂嵌套或人为错标题仍会影响结果。

### 49. 为什么结构化文档适合根据标题切分？

**参考回答。** 标题通常表达主题边界，按标题切分能让一个块尽量围绕一个事实或概念；标题路径也能作为检索上下文和可读引用。比如“开放时间”和“建筑布局”不应被同一个固定窗口混在一起。它还让 Parent Section 与原始资料章节自然对应；但如果章节过长，仍需再切 Child，章节过短则需要合并或接受碎片。

### 50. Parent-Child Chunking 解决什么问题？

**参考回答。** 它把“用来检索的单位”和“用来回答的上下文单位”分开：Child 小，向量语义集中，便于精确匹配；Parent 大，保留完整章节、条件和上下文，适合交给 LLM。它缓解小 Chunk 缺背景与大 Chunk 难检索之间的矛盾。Parent-Child 是组织与上下文恢复策略，不是另一路检索器，也不是 Rerank。

### 51. Parent 和 Child 分别应该存储什么？

**参考回答。** Parent 保存完整 Section 的标题上下文和正文，以及文档、修订号、章节索引等 Metadata；Child 保存同一标题上下文加该 Section 中较小正文、Parent ID、Part Index、Token 数和 `chunk_id`。当前 Parent 由在线构建的 `ParentStore` 放在内存中，Child 向量和 Payload 存在 Qdrant。Parent 应与 Child 同源，否则恢复出的上下文可能与向量不匹配。

### 52. Chunk 的 Metadata 应该包含哪些信息？

**参考回答。** 至少包括稳定的 `document_id`、文档修订号、标题、来源、章节路径、时间或版本信息；用于检索关联的 `parent_id`、`chunk_id`、章节和块序号；以及用于治理的文档类型、资料验证时间等。本项目还保存 `doc_id` 兼容字段、媒体类型、原始正文摘要、景点与类别。ID 要稳定且不能靠标题临时生成，来源字段要便于定位原文。

### 53. 如果答案刚好位于两个 Chunk 的边界，应该怎么办？

**参考回答。** 常见方法是设置适度的块间 Overlap，让两个块都包含边界句子；同时尽量尊重段落或句子边界，并把完整 Parent 用于生成。当前 Child 最大约 300 Token、Overlap 至多 40，命中 Child 后可恢复到 Parent Section；如果答案跨两个 Parent，则需要多路证据融合。Overlap 过大也会制造重复召回，因此要结合评估调整。

## 第六章　Embedding

### 54. 什么是 Embedding？它的输出是什么？

**参考回答。** Embedding 是模型把一段文本编码成固定维度浮点向量的过程，向量中的方向表达模型学到的语义特征。本项目使用 `Qwen/Qwen3-VL-Embedding-8B`，Qdrant Collection 的向量大小为 4096。一个 Chunk 编码成一条向量，查询也使用同一模型编码；相似度使用 Collection 配置的 Cosine。

### 55. Embedding 模型的维度是什么意思？

**参考回答。** 维度是每条向量包含的数值个数。当前模型的向量是 4096 维，所以 Qdrant `VectorParams.size` 必须是 4096，每条记录写入相同长度的数组。维度越高不一定必然越好，还要看训练目标、数据、语义质量、存储和计算成本；维度首先是一个必须与 Collection Schema 和模型版本一致的工程契约。

### 56. 为什么不同 Embedding 模型生成的向量不能直接混用？

**参考回答。** 不同模型有不同训练目标、Tokenizer、维度和坐标系，即使恰好都是 4096 维，同一个概念的位置也没有共同定义。把模型 A 的文档向量与模型 B 的查询向量比较，得到的相似度基本没有可解释意义；甚至维度不一会直接写入失败。项目 Manifest 记录 `embedding_model`，更换模型时必须把它视为新的索引世代。

### 57. 如果更换 Embedding 模型，需要做什么？

**参考回答。** 不能只改配置继续查询旧 Collection。要用新模型重新编码全部 Child，建立独立的新 Collection，同时更新文档与查询模型，完成离线评估和数量、引用校验后再切换；旧 Collection 保留一段回滚窗口。维度或距离配置也可能变化，因此当前 `rebuild_collection_data` 的原地重建只适合本地可停服场景，生产迁移应版本化并通过别名切流。

### 58. 什么是向量维度不匹配？

**参考回答。** 例如 Collection 配置 1024 维，Embedding 返回 4096 维，Qdrant 就不能按该 Schema 写入或比较；同一批返回里维度不一致也会失败。当前 `_embed_chunks` 会检查返回数量、空向量以及同批向量维度是否一致，创建 Collection 时用实际向量长度设置 `size`。更换模型时仍要检查所有历史 Point，而不只是新写入的批次。

### 59. Query 和 Document 使用同一个 Embedding 模型有什么意义？

**参考回答。** 只有处于同一训练和投影空间，查询向量与文档向量的余弦相似度才有意义。模型通常针对查询—文档相关性训练，而不只是判断两段相同文字。本项目 Service 用同一 `create_embeddings` 工厂编码建库 Chunk 和在线查询；这是配置不变量，不能一边用旧模型、一边用新模型却仍连接同一个 Collection。

### 60. Embedding 模型是否有最大输入长度限制？

**参考回答。** 有，限制以模型 Tokenizer 计算，超过上下文可能被截断、拒绝或报错，具体上限要查所调用模型和接口，不能按字符数估。当前切分用 `cl100k_base` 控制在约 300 Token，但该 Tokenizer 是本地切分预算，不保证与远端模型的真实 Tokenizer 完全相同，所以仍需按服务限制留安全余量。

### 61. 为什么需要关注 Tokenizer？

**参考回答。** Tokenizer 决定文本如何切成 Token，直接影响块长、Embedding 上下文、关键词词项和模型计费。中文字数、Word 数和 Token 数不是一一对应；同一段文本在不同 Tokenizer 下计数也可能不同。当前项目分别使用 `tiktoken` 的 `cl100k_base` 控制 Child 预算、`jieba.cut` 给 BM25 分词，面试时不能说它们做的是同一件事。

### 62. 如何选择 Embedding 模型？

**参考回答。** 要看目标语言与领域、检索质量、最大输入、维度、调用延迟与成本、是否允许多模态、服务可用性和隐私；必须用固定 Golden Dataset 比较候选模型，而不是只看榜单。还要考虑部署与迁移成本。当前选用服务化 Qwen Embedding 是学习项目的现成方案，没有证据证明它对该知识库必然最优。

## 第七章　Qdrant 与向量索引

### 63. 为什么选择 Qdrant？

**参考回答。** Qdrant 原生支持向量、Payload、过滤、HNSW、批量 Upsert 和删除，既有 Python 客户端本地模式，也能迁移到服务端；对当前项目而言配置直观，容易观察 Point 与集合行为。这个选择主要满足学习与本地 MVP，并不表示它天然比其他向量库好。真正选型要比较数据规模、过滤、多租户、运维、备份、延迟和成本。

### 64. Qdrant 中 Collection、Point、Vector、Payload 分别是什么？

**参考回答。** Collection 是一组具有相同向量配置的记录；Point 是带唯一 ID 的一条记录；Vector 是用于相似度检索的数值数组；Payload 是与 Point 关联的 JSON 信息，例如正文和 Metadata。当前每个 Child 是一条 Point，向量为 4096 维 Cosine，Payload 包含 `page_content` 及文档、修订、Parent、Chunk 等 Metadata。

### 65. 一个 Chunk 在 Qdrant 中对应什么？

**参考回答。** 当前一个可检索 Child Chunk 对应一条 Point。Point ID 由 `point_id_for_chunk(chunk_id)` 生成 UUID5；`chunk_id` 是对文档身份、章节序号、块序号和完整正文计算的 SHA-256；Payload 保存正文和 Metadata。Parent 不作为当前在线 Dense 的独立 Point 存储，官方 `ParentDocumentRetriever` 通过 DocStore 将它补回。

### 66. 为什么需要给 Point 设置唯一 ID？

**参考回答。** 唯一 ID 让写入具备寻址和幂等语义：相同 Chunk 再次同步会更新同一 Point，不会无限新增重复记录；删除时也能精确指定目标。当前不用随机 UUID，而是对稳定 `chunk_id` 做 UUID5，使同一身份在不同运行中得到同一 Point ID。内容变化会改变 `chunk_id`，新 Point 写入后再按 Registry 清理旧 Point。

### 67. `upsert` 是什么？如果 ID 已存在会发生什么？

**参考回答。** Upsert 是 update or insert：ID 不存在就插入，存在则覆盖或更新该 Point 的向量和 Payload，而不是新建一条重复记录。当前先计算全部所需向量，再按每批最多 32 条执行 `upsert(wait=True)`；重复同步同一个 ID 通常幂等。它不能替代旧 Point 清理，因为内容变化后生成的新 `chunk_id` 可能对应一个新的 Point ID。

### 68. `wait=True` 有什么意义？

**参考回答。** 它让客户端等待 Qdrant 确认本次 Upsert 或 Delete 操作已按语义应用，而不是操作刚排队就继续执行。当前用它逐批写、删，并在最后做精确 Point Count 校验，便于本地同步发现失败；它只覆盖单个数据库操作，不让多批 Upsert、Delete、Manifest 和 Registry 自动组成一个事务。

### 69. `scroll` 和 `search` 有什么区别？

**参考回答。** `search` 或查询 API 根据查询向量计算相似度并排序，目标是在 Collection 中找相关点；`scroll` 按 ID 和过滤条件分页遍历，不需要查询向量，也不做相关性排名。工程上会用 Scroll 导出、盘点或批处理全量数据，用 Search 做在线 Dense Retrieval；当前主要的读取旧向量使用按 ID 的 `retrieve`。

### 70. 如何删除某个文档对应的全部 Chunk？

**参考回答。** Registry 为每个 `doc_id` 保存当前版本的 `chunk_ids`。删除文档时，同步逻辑把这些 ID 逐个转换为稳定 UUID5 Point ID，再调用 Qdrant `delete(points_selector=...)`。也可以设计 `document_id` Payload Filter 做整文档删除，但当前实现选择显式 ID 列表，依赖 Registry 完整，并能避免模糊过滤误删。

### 71. 什么是 Manifest？你的项目为什么需要它？

**参考回答。** Manifest 是发布快照的清单，记录一次同步的 `build_id`／`run_id`、时间、Collection、Embedding 模型、精确 Point Count、操作类型，以及编码、复用、写入、删除数量。它让检索和审计知道当前采用哪个索引版本，也便于排查“模型、数量或操作记录是否符合预期”。当前 Manifest 没有 `vector_size` 字段，这是可补充的审计项。

### 72. 如果向量库的数据和 Manifest 中记录的数量不一致，怎么办？

**参考回答。** 先停止把 Manifest 当作绝对真值，执行只读诊断：比较实际精确 Count、Registry 中所有 Chunk ID 的差集、Collection 配置和 Embedding 模型。小幅异常要看是否存在未发布的局部 Upsert 或人工修改；模型、维度不符应按新索引处理。当前同步会在发布 Manifest 前校验数量并在异常时抛错，但不提供自动修复；干净恢复通常是对固定版本全量重建，生产环境则从可用快照或版本化 Collection 恢复。

## 第八章　Dense Retrieval 与 BM25

### 73. 什么是 Dense Retrieval？

**参考回答。** Dense Retrieval 把查询和文档编码为连续稠密向量，再按向量空间距离找近邻。它能捕捉同义、改写和跨词表的语义相似性，不要求问题与正文共享原词。当前 Dense 路使用 Qdrant 中的 Child 向量，`candidate_depth` 默认取 20；默认 Parent 模式随后再找回 Parent，`hybrid_child` 模式直接保留 Child。

### 74. 什么是 Sparse Retrieval？

**参考回答。** Sparse Retrieval 用高维、多数分量为零的词项表示文本，根据词项匹配、权重和语料统计打分。BM25 是典型稀疏检索，擅长精确词、数字、专有名词和较短的查询；它没有神经网络 Embedding 的跨词表语义能力。这里“稀疏”描述表示方式，不代表只能用于某种语言。

### 75. Dense Retrieval 和 BM25 有什么区别？

**参考回答。** Dense 比较学习到的语义向量，能召回没有字面重合的内容；BM25 比较词项与统计权重，精确匹配可解释、无需 Embedding，但对同义改写较弱。二者原始分数尺度完全不同。当前把 Dense 与基于中英文文本的 BM25 做成两路候选，经 RRF 按名次融合，以覆盖语义和关键词优势。

### 76. BM25 的基本原理是什么？

**参考回答。** BM25 对查询中的词项逐项计算匹配贡献：词项在当前文档出现得越多贡献通常越大、越稀缺的词越有区分度，同时用文档长度做归一；最后把各词贡献相加并排序。它仍是“查询词是否出现以及权重如何”的检索模型，不会像 Dense 一样因为概念相近但没有任何共享词而自然召回。

### 77. BM25 中的 TF、IDF 分别是什么？

**参考回答。** TF 是词频，表示词项在文档中出现的次数；IDF 是逆文档频率，语料中包含该词的文档越少，权重通常越高，因为“故宫”“票价”比“的”“是”更有区分度。BM25 不是直接用原始 TF，而是经过饱和函数，避免词频增长带来无限线性收益；IDF 则体现该词在整个语料中的稀缺性。

### 78. BM25 为什么需要考虑文档长度？

**参考回答。** 长文档包含某个词的机会和次数天然更大，若不归一，会偏向长块。BM25 用当前文档长度相对平均文档长度缩放 TF 贡献，`b` 决定归一强度。这样同样出现一次查询词，较短、较聚焦的段落通常得到更合理的权重；不过 Chunk 大小仍应相对稳定，避免资料固有长度造成偏置。

### 79. BM25 的 `k1` 和 `b` 参数分别是什么？

**参考回答。** `k1` 控制词频饱和速度：越大，词频从一次增加到多次仍能较明显加分；`b` 控制文档长度归一化，0 表示不完全使用长度惩罚，1 表示完整按相对长度归一。常见起点约为 `k1=1.2–2.0`、`b=0.75`，但不是本项目已调优结论；应结合 Chunk 分布和评估集选择。

### 80. 为什么中文 BM25 检索需要分词？

**参考回答。** 很多 BM25 实现按空格或标点得到词项；中文句子没有天然空格，不切分会把整句当作词，无法命中局部关键词。当前 `jieba_tokenize` 用 `jieba.cut(text)` 生成词并过滤纯空白，让“天坛”“开放时间”等词成为 BM25 Token。分词错误也会降低召回，例如专有名词切坏，因此需要对景点词表做验证或补充词典。

### 81. `jieba.lcut_for_search` 是什么？

**参考回答。** 它是 jieba 的搜索引擎模式，先做一次细粒度切分，再对长词补充二、三字子词，目的是提高短查询召回。但当前项目没有使用 `lcut_for_search`，实际函数是 `jieba.cut(text)` 加空白过滤，属于精确模式接口，而且 `jieba.cut` 返回生成器。面试时必须以仓库为准；若要改成搜索模式，应重新评估噪声与 BM25 指标。

### 82. 为什么你的 Tokenizer 需要进行 NFKC 归一化和大小写转换？

**参考回答。** 原则上是把全角／半角、兼容字符和大小写等不同写法归到较一致的形式，减少“ＡＢＣ”与“ABC”、全角数字与半角数字的无效词表分裂。但当前 `jieba_tokenize` 没有做 NFKC，也没有统一大小写；它只做 jieba 分词并过滤空白。NFKC 和 casefold 是合理的改进建议，实施后需要验证数字、符号和专有名词没有被错误合并。

### 83. 哪些场景下 BM25 可能比 Dense Retrieval 更好？

**参考回答。** 精确的票号、日期、价格、数字、人名、机构名、景点专名，或查询中的罕见实体，都能从词项匹配与 IDF 获益；长度相对均匀且词项可靠的资料也适合 BM25。当前用两路并行（逻辑上独立）候选，让“273 公顷”“周一闭馆”这类精确线索不只依赖模型语义。是否更好仍要用相应题型验证，不能仅凭直觉。

### 84. 哪些场景下 Dense Retrieval 可能比 BM25 更好？

**参考回答。** 用户用“紫禁城”问资料中的“故宫”、用口语概括概念、问题与原文没有共享关键词，或需要容忍同义改写时，Dense 更有优势；经过领域训练的模型还能泛化一些语义关系。它并非万能，精确数字、长尾专名和模型未见领域可能变弱。因此当前项目将 Dense 与 BM25 结合，而不是宣称 Dense 在所有问题上更强。

## 第九章　Hybrid Search 与 RRF

### 85. 什么是混合检索？

**参考回答。** 混合检索让多个互补的 Retriever 分别召回候选，再合并结果。当前是 Dense 加 BM25：Child 精确模式把两路 Child 按 `chunk_id` 做 Ensemble；默认 Parent 模式把 Dense 找回的 Parent 与 Parent BM25 按 `parent_id` 做 Ensemble。Hybrid 的核心是组合不同相关性信号，融合算法本身可以另选。

### 86. 为什么 Dense 和 BM25 需要结合？

**参考回答。** Dense 擅长语义近似和改写，BM25 擅长精确字面、数字与专名，两者错误并不完全重叠。一个块可能语义相关但漏了关键实体，也可能关键词命中却语义偏题；融合可提高候选覆盖的稳健性。但组合会增加两路查询、内存和融合复杂度，权重不当时也可能放大噪声，所以需要用评估集证明收益。

### 87. 为什么不能直接把 Dense Score 和 BM25 Score 相加？

**参考回答。** 两种分数不是同一尺度：Dense 的 Cosine 与模型和向量分布有关，BM25 受语料 IDF、文档长度、`k1`、`b` 影响，理论范围和分布都不同；直接相加会让数值范围更大的一路无意中支配结果。可以归一化后校准，或用学习排序融合；本项目选择基于名次的加权 RRF，回避原始尺度，但也牺牲了部分分数差距信息。

### 88. 什么是 Reciprocal Rank Fusion（RRF）？

**参考回答。** RRF 不看不同 Retriever 的原始分数，而看同一对象在各结果列表中的名次；排名越高，对总分的贡献越大，再把各列表的贡献相加并重新排序。它适合融合性质不同的排序器，简单且无需联合训练。它仍需要可靠的对象身份 Key，并受候选深度、权重和 `c` 影响。

### 89. RRF 的计算公式是什么？

**参考回答。** 常见加权形式是 `RRF(d)=Σ_i w_i/(c+rank_i(d))`，`rank` 从 1 开始；若某一路没有召回 `d`，该路贡献为 0。当前 `EnsembleRetriever` 源码正是对每路从 1 枚举，并累加 `weight / (rank + c)`，最终降序排列。项目权重默认 Dense 0.5、BM25 0.5，`c=60`，两路候选深度默认 20，最终截到默认 Top-5。

### 90. RRF 中的 `k` 或 `c` 参数有什么作用？

**参考回答。** `c` 是平滑常数；在当前公式中它放在分母并与排名相加。值越大，第 1 名与后续名的相对优势越小，融合更平缓；值越小，高位排名差距越显著。项目配置名是 `RRF_CONSTANT`，默认 60。它不是重试次数，也不改变单个 Retriever 的原始排序，只改变跨路融合的敏感度。

### 91. Weighted RRF 和普通 RRF 有什么区别？

**参考回答。** 普通 RRF 通常给每一路相同权重；加权 RRF 在每路倒数排名贡献前乘 `w_i`，表达对某一路的偏好。当前默认两路各 0.5，并要求之和为 1；常见实验是 0.4／0.6，但代码并不假定它更好，必须用固定问题集评估。权重改变影响的是融合偏好，不是 Embedding 或 BM25 的内部打分。

### 92. 如果一个文档同时出现在 Dense 和 BM25 的结果中，会发生什么？

**参考回答。** `EnsembleRetriever` 按 `id_key` 识别为同一个对象，把它在两路的贡献相加；重复文档经去重后只保留一份。当前 `hybrid_child` 用 `chunk_id`，默认 Parent 模式用 `parent_id`。如果两路把它分别排第 1，总贡献就是两个权重各乘 `1/(1+c)`，总分高于只被一路高位召回的候选。

### 93. 如果一个文档只出现在某一路检索结果中，是否还有机会进入最终结果？

**参考回答。** 有机会。它只有命中的那一路贡献，例如 Dense 第 1 名得到 `w_dense/(1+c)`，未命中的 BM25 贡献为 0；只要这个数足以排在前面，仍可进入 Top-K，尤其当另一路没有更强候选时。向量模型尤其可能召回到语义相关但没有共同关键词的 Chunk，因此融合不是要求两路同时命中。

### 94. 为什么你使用 LangChain 的 `EnsembleRetriever`？

**参考回答。** 它已经提供按 Key 去重、加权倒数排名累加和排序的统一实现，并且能接收 Dense 与其他 LangChain Retriever，减少自己复制融合逻辑的风险。项目显式配置 `weights`、`c`、`id_key`，并核对了源码中排名从 1 开始的公式。需要更复杂的过滤、校准或监控时，也可以替换为自定义融合。

### 95. `weights`、`c`、`id_key` 分别有什么作用？

**参考回答。** `weights` 给每一路排序贡献乘权重，顺序必须与 retrievers 一致；`c` 是倒数排名分母中的平滑常数；`id_key` 指定去哪项 Metadata 取唯一身份，决定哪些结果会被累积为同一对象。当前 Child 融合必须用 `chunk_id`，Parent 融合必须用 `parent_id`；若取错 Key 会漏掉匹配字段或把不同对象错误合并。

## 第十章　Parent-Child Retrieval

### 96. 什么是 Parent-Child Retrieval？

**参考回答。** 它是先检索更细的 Child，再根据关联 ID 找回相应 Parent 的策略。检索器面对小而聚焦的 Child，提高定位精度；生成器看到完整 Parent Section，获得更连续的上下文。当前 `hybrid_child` 保留命中的 Child 并附带 Parent 内容；默认 `parent_document` 则用官方 `ParentDocumentRetriever` 直接把父级文档交给后续评分与生成。

### 97. 为什么不直接检索 Parent？

**参考回答。** Parent Section 可能包含很多句子和多个事实，一个向量要代表全部内容，局部问题对应的信号容易被稀释；关键词也分散在更长文本里。当前 Dense 路选择 Child 就是为了更精确表示局部语义。BM25 默认仍直接检索 Parent，因为关键词检索在较长文本中有不同的统计特性；项目提供两种模式做对照，而不是声称 Parent 一定不能检索。

### 98. 为什么不直接把 Child 作为最终上下文？

**参考回答。** Child 虽然有定位优势，但可能缺少前因后果、条件、否定范围或完整列表；只给 Child，生成模型容易把局部片段过度概括。恢复 Parent 可以提供完整章节。缺点是 Parent 太长会增加噪声、Token 和时延，因此需要控制 Parent 粒度，并在命中多个同 Parent 的 Child 时去重。

### 99. Parent 和 Child 的切分粒度应该如何选择？

**参考回答。** Parent 应按语义完整边界，例如一个二级 Section；Child 应足够小以便准确表示单一事实，又不短到失去句子关系。当前 Parent 是标题切出的完整二级 Section，Child 的标题加正文预算约 300 Token。合理做法是固定问题集上同时观察检索 Recall、最终 Faithfulness、上下文长度与延迟，而不是凭一个固定数字认定最优。

### 100. Parent-Child 和普通 Chunking 有什么区别？

**参考回答。** 普通 Chunking 通常只有一个块层级，同一个块既负责检索，又原样负责生成。Parent-Child 明确定义两种粒度和查找关系：小 Child 用于索引与定位，大 Parent 用于上下文恢复。它增加 ParentStore、ID 关联、去重与一致性成本，但可以分别优化召回粒度和答案上下文。

### 101. `ParentDocumentRetriever` 的检索流程是什么？

**参考回答。** 配置 `id_key="parent_id"` 后，它把 Child 的向量检索结果作为线索，从 DocStore 读取对应 Parent，并返回 Parent。当前默认模式把本地 Qdrant VectorStore 与 `InMemoryStore` 形式的 ParentStore 配在一起，父级检索器返回 Parent，再与 Parent BM25 做 RRF。官方检索器未暴露精确命中的 Child ID，所以该模式引用范围是 Parent，`chunk_id` 为 `null`。

### 102. Child 是存储在向量数据库中，还是内存中？

**参考回答。** 当前 Child 的正文、Metadata 和向量持久化在本地 Qdrant；Parent 则在 Graph 构建时由 `load_corpus` 读取并装入 `InMemoryStore`。因此即使选择 `hybrid_child`，Qdrant 能取出命中 Child，恢复完整 Parent 仍依赖进程内 ParentStore。这种设计便于学习和小资料集，但不是持久化 DocStore，也不适合进程频繁重启的大规模服务。

### 103. Parent 是如何根据 Child 找到的？

**参考回答。** 每个 Child 都有 `parent_id`。可以在 `ParentStore` 中按该 ID 直接查询 `InMemoryStore.mget`；若 Child 暂缺 `parent_id`，还会用 `(document_id, section_index)` 查辅助映射。当前 Parent ID 由 `document_revision_id` 与章节序号计算，保证同一文档修订内的 Section 身份稳定。

### 104. `docstore` 和 `vectorstore` 分别负责什么？

**参考回答。** `vectorstore` 保存可检索的向量及其检索元数据，负责相似度搜索；`docstore` 按 ID 保存完整文档，负责根据 `parent_id` 取回 Parent 正文。当前 Qdrant 是向量库，`ParentStore` 内部 `InMemoryStore` 是文档库。二者必须来自同一资料快照，否则可能检索到新版 Child、却恢复旧版或缺失的 Parent。

### 105. 如果 Child 检索成功，但是 Parent 不存在，应该怎么办？

**参考回答。** 不应悄悄编造 Parent。当前 `get_for_chunk` 返回 `None`，引用构造仍会把命中的 Child 作为 `matched_content`，同时记录“引用未找到对应 Parent”的警告；`parent_content` 为空。更严格的生产策略可以保留 Child 降级展示并告警索引不一致，或阻止生成前缺少必要上下文的回答，并重建 ParentStore。
