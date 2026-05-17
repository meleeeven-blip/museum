# RAG 一句话（Chroma + 多格式 + Top-K + BGE-Reranker）面试逐条拆解

> 原句：基于 ChromaDB 构建 RAG 知识库：支持 PDF/Word/Excel/HTML/图片 OCR 多格式文档解析与结构化入库，向量召回 Top-K + BGE-Reranker-v2-m3 交叉编码精排，解决双塔模型召回精度不足的问题。

以下每条结构：**定位**（本仓库文件/模块）+ **约 30 秒口述**。

---

## 1. 基于 ChromaDB 构建 RAG

**定位**

- `src/knowledge/implementations/chroma.py`：`ChromaKB`、`PersistentClient`、`collection.add/query`
- `src/knowledge/__init__.py`：注册 `chroma` 类型并创建 `KnowledgeBaseManager`

**口述**

Chroma 做本地持久化向量库，适合开发和小规模部署。入库时把 chunk 文本、metadata、id 写入 collection，查询时对 query 做 embedding 再 ANN 检索。生产上要清楚单机存储与并发上限，规模上来可评估 Milvus/PGVector 等。

---

## 2. Collection / 隔离 / 元数据

**定位**

- `chroma.py`：按 `db_id` 建 collection；chunk 的 `metadata` 含 `chunk_id`、`file_id` 等（见 `prepare_item_metadata`、`split_text_into_chunks` 相关逻辑）

**口述**

每个业务库用 `db_id` 区分，对应独立 collection 或命名空间，避免向量混存。metadata 用于过滤和溯源，例如文件来源、chunk_id。面试可强调：检索不只靠向量，还要能解释「结果来自哪段原文」。

---

## 3. Embedding 维度与换模型

**定位**

- `src/config/static/models.yaml`：`EMBED_MODEL_INFO`（如 `siliconflow/BAAI/bge-m3`，dimension 1024）
- `chroma.py`：`OpenAIEmbeddingFunction` + `collection_metadata` 记录 `embedding_model`

**口述**

向量维度与 collection 强耦合，换 embedding 通常要**重建索引**或新 collection 双写灰度。线上用离线 Recall@k 验证后再切流量，避免一次性替换导致检索质量回退。

---

## 4. 多格式解析（总览）

**定位**

- `src/knowledge/indexing.py`：`SUPPORTED_FILE_EXTENSIONS`、`process_file_to_markdown`
- Chroma 入库：`src/knowledge/implementations/chroma.py` → `add_content` → `process_file_to_markdown` / `process_file_to_json` / URL

**口述**

统一先转成**可切分的文本/Markdown**（或 JSON 结构化），再 chunk、embedding、入库。多格式的难点是噪音（HTML 导航、Excel 合并单元格）和扫描件依赖 OCR，需要分层策略而不是一个 loader 打天下。

---

## 5. PDF / Word / Excel / HTML

**定位**

- `indexing.py`：`process_file_to_markdown` 分支（PDF、docx、html、xlsx 等）
- PDF：常配合 `PyPDFLoader` 或 OCR 分支（见下文 MinerU/PaddleX 调用）
- Excel：`pandas` / `to_markdown`（文件内可见）
- HTML：`markdownify` 等转 md

**口述**

Word/HTML 偏文本抽取；Excel 常转表格 markdown；PDF 分电子档（直接抽字）和扫描档（要走 OCR）。我们项目里对复杂 PDF/图还会走 MinerU 或 PaddleX 服务做版式+OCR。

---

## 6. 图片 OCR 路径

**定位**

- `src/plugins/_ocr.py`：本地 **RapidOCR + PP-OCRv4** ONNX
- `indexing.py`：按配置调用 `ocr.process_file_mineru` / `process_file_paddlex`
- `src/plugins/mineru.py`、`src/plugins/paddlex.py`：解析管线封装

**口述**

图片/扫描件先 OCR 出文本再入库。仓库里至少有本地 RapidOCR（PP-OCRv4），以及 MinerU、PaddleX 等远程或重型解析可选，按部署和效果选型。

---

## 7. 「结构化入库」—— chunk

**定位**

- `src/knowledge/utils/kb_utils.py`：`split_text_into_chunks`，`MarkdownTextSplitter`，默认 `chunk_size=1000`、`chunk_overlap=200`
- `chroma.py`：`add_content` 里 `_split_text_into_chunks`（或走 kb_utils）

**口述**

结构化入库在这里主要指：**统一 chunk 边界 + 稳定 chunk_id + metadata**。默认按 Markdown 友好切分并带重叠，减少跨块语义断裂。业务上还可按标题/表格单独策略优化。

---

## 8. 向量召回 Top-K

**定位**

- `src/knowledge/implementations/chroma.py`：`aquery` 里 `top_k = kwargs.get("top_k", 10)`，`collection.query(..., n_results=top_k)`
- `src/knowledge/manager.py`：`aquery` 包装各实现并接 rerank

**口述**

先取 Top-K 是为了在延迟和召回之间折中：K 太小漏答案，太大 rerank 成本高。相似度用距离转 `score`（如 `1 - distance`），再可选阈值过滤。

---

## 9. BGE-Reranker-v2-m3 交叉编码精排

**定位**

- `src/config/static/models.yaml`：`RERANKER_LIST` → `siliconflow/BAAI/bge-reranker-v2-m3`
- `src/models/rerank.py`：`OnlineReranker`，HTTP POST rerank API，`compute_score`
- `src/knowledge/manager.py`：`config.enable_reranker` 时对 `results` 算 `rerank_score` 并**按分数降序排序**

**口述**

向量检索是双塔近似匹配，排序能力有限。Cross-encoder rerank 对「query + 每条候选」联合打分，更准但更慢，所以只对 Top-K 做精排。配置里用 BGE 系列 rerank 与中文场景较常见。

---

## 10. 「解决双塔召回精度不足」怎么说才专业

**定位**

- 概念题；实现上双塔 = embedding 相似度（`chroma.query`）

**口述**

双塔把 query 和 doc **分别编码**再算相似度，速度快但交互能力弱，专有名词、细粒度条件容易排错。精排用交叉编码显式建模 query-doc 对，通常能显著提升 Top 序，但成本更高，所以采用「先召回 K，再精排」的两阶段架构。

---

## 11. 评估与 A/B（加分）

**定位**

- `test/eval_retrieval_offline.py`：离线 Recall@k / MRR

**口述**

上线前用标注集看 Recall@k、MRR；线上可看点击率、无结果率、延迟。对比「仅向量」与「向量+rerank」验证收益，避免为 rerank 而 rerank。

---

## 12. 工程细节：rerank 失败降级

**定位**

- `manager.py`：`except` 时给默认 `rerank_score`，避免整条查询挂掉

**口述**

Rerank 依赖外部 API，必须容错：失败则退回向量分数顺序或原始顺序，并打监控告警，保证主链路可用。

---

## 13. 瓶颈与优化（系统题）

**口述**

瓶颈常在 **embedding 批量入库**、**向量库查询**、**rerank HTTP**。优化手段包括：批量限流、减小 K、缓存热门 query、异步入库队列、读写分离与扩容向量库。

---

## 14. 安全与合规（简述）

**口述**

文档可能含敏感信息：权限控制、租户隔离、日志脱敏；走第三方 embedding/rerank 时需考虑数据出境与密钥管理（`.env` / KMS）。

---

## 15. 端到端一句话（面试收尾）

**口述**

上传多格式文件 → `indexing` 转文本/markdown → chunk → Chroma 向量索引；查询时 Top-K 向量召回 → BGE reranker 精排 → 返回带溯源 metadata 的结果。双塔负责广度和速度，交叉编码负责最终排序质量。
