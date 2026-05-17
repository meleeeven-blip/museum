# Museum-AI 面试问答总结

## 1. ReAct、LangGraph、Function Calling 关系

- 项目整体执行框架是 `LangGraph`，不是前端 React。
- 这里说的 ReAct 是“思考-行动-观察”的 Agent 模式。
- 实现方式是：`LLM 节点 + Tool 节点 + 条件边循环`。
- 在 `src/agents/chatbot/graph.py` 中：
  - `llm_call()`：加载模型并 `bind_tools`
  - `dynamic_tools_node()`：`ToolNode(...).ainvoke(state)` 执行工具
  - `tools_condition`：判断是否继续走 tools 或结束

简化流程：
1. 模型看到工具 schema（`bind_tools`）
2. 产出 `tool_calls`
3. `ToolNode` 执行工具，产生 `ToolMessage`
4. 回到模型继续推理，直到最终答案

---

## 2. `@tool` / `StructuredTool.from_function` / docstring

### `@tool` 做了什么

- 把 Python 函数包装成 LangChain Tool（`BaseTool`）
- 从函数签名和类型注解推导参数 schema
- 从 docstring 提取工具描述
- 让函数进入 function calling 体系（可被模型调用）

### docstring 是什么

- 函数/类/模块开头的三引号说明文本
- 在工具场景中既给人看，也会作为工具描述提供给模型

### `StructuredTool.from_function` 动态实现了什么

- 在 `src/agents/common/tools.py` 中，遍历 `knowledge_base.get_retrievers()`
- 为每个知识库动态生成一个工具（如 `query_xxx`）
- 绑定统一 `args_schema`（`KnowledgeRetrieverModel`）
- 绑定元信息 `name/description/metadata`

---

## 3. `chatbot/tools.py` 和 `common/tools.py` 为什么分开

- `src/agents/common/tools.py`：公共工具底座（跨 agent 复用）
- `src/agents/chatbot/tools.py`：chatbot 专属工具装配层
- 分层好处：
  - 复用性高
  - 维护边界清晰
  - 权限/暴露范围可控
  - 多 agent 扩展更容易

---

## 4. RAG 入库链路与关键点

典型链路：
文件 -> `process_file_to_markdown()` -> 文本 -> `MarkdownTextSplitter` 切分（默认 `1000/200`） -> `collection.add(...)` -> embedding -> 向量索引 + 元数据存储

### Chunk 切分实现

在 `src/knowledge/utils/kb_utils.py`：
- `split_text_into_chunks()` 使用 `MarkdownTextSplitter`
- 默认 `chunk_size=1000`、`chunk_overlap=200`
- chunk id 形如 `{file_id}_chunk_{i}`
- 另有 `split_text_into_qa_chunks()`（按 QA 分块）

### 面试易问细节

- 为什么是 `1000/200`（召回覆盖 vs 成本 vs 语义完整性）
- 字符切分 vs token/结构切分
- chunk id 幂等与去重
- metadata 设计（过滤、溯源、审计）
- embedding 维度耦合与索引重建
- 批量写入、重试、限流、部分失败恢复
- HNSW 参数与召回/延迟权衡

---

## 5. Recall@K / MRR（常见写成 MRR，不是 MMR）

### Recall@K
- 看前 K 条是否包含正确文档
- 衡量“有没有召回到”

### MRR (Mean Reciprocal Rank)
- 看第一个正确结果排第几
- 单题分数 = `1/rank`
- 衡量“排得靠不靠前”

补充：
- `MMR`（Max Marginal Relevance）是去冗余重排算法，不是这里的评估指标 MRR

---

## 6. 向量召回与 reranker 精排技术

### 项目内当前实现

- 向量召回：`ChromaDB` + embedding（如 BGE-M3）进行 ANN 检索
- 精排：`src/models/rerank.py` 的在线 reranker（如 `bge-reranker-v2-m3`）

### 已修正点

- `src/knowledge/manager.py` 中已改为按 `rerank_score` 降序返回
- 即从“只打分不排序”改为“真正精排生效”

---

## 7. BM25、混合召回、精排边界

- BM25 本质是关键词召回器（词频统计）
- BGE reranker 是 cross-encoder 精排器
- 标准两阶段通常是：
  - `BM25 + 向量` 混合召回（提高覆盖）
  - 再用 reranker 精排（提高排序质量）

说明：
- “向量后再用 BM25 排一下”更像轻量重排，不等于主流意义的精排

---

## 8. MCP 在项目里的实现与面试点

### 实现

- `src/agents/common/mcp.py`：定义 `MCP_SERVERS`、初始化 `MultiServerMCPClient`
- `get_mcp_tools(server)`：动态拉取远端工具并缓存
- `graph.py` 的 `_get_invoke_tools()`：把 MCP 工具并入可用工具集合
- 最终和本地工具一样进入 `bind_tools -> ToolNode` 执行闭环

### 当前启用情况

- 实际启用的 server：`sequentialthinking`
- 其他示例（time/mysql/chart）在代码中为注释状态

### 面试高频

- MCP 价值：工具扩展解耦
- 故障降级：server 不可用时如何处理
- 缓存策略：为何缓存、何时失效
- 安全治理：白名单、权限、审计
- 可观测性：成功率、延迟、错误分布

---

## 9. 不用 LangChain 怎么做 Function Calling

可以手写最小闭环：
1. 手写 tools JSON schema
2. 请求模型并携带 tools
3. 解析 `tool_calls`
4. 本地执行函数并把结果以 tool message 回填
5. 循环直到模型返回最终答案

需要自己补齐：
- 参数校验、异常处理、重试超时
- 并发调度、路由状态机
- 观测与 tracing

---

## 10. 离线评估脚本（已新增）

新增文件：
- `test/eval_retrieval_offline.py`
- `test/eval_samples.template.jsonl`

功能：
- 读取评测集（`query + gold_chunk_id(s)`）
- 调用知识库检索
- 输出 `Recall@k` 与 `MRR`
- 支持保存明细报告

常见运行注意：
- PowerShell 里不要用 `<你的db_id>` 占位符
- 需要真实 `db_id`
- 环境需有可用模型 provider API Key

