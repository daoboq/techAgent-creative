# teachAgent 项目流程图

本目录提供三份产物：

- `teachAgent-project-flow.drawio`：可编辑的多页 draw.io 文件
- `teachAgent-overview-flow.svg` / `.png`：整体系统数据流
- `teachAgent-langgraph-flow.svg` / `.png`：LangGraph 节点、条件边和 LLM 调用

重新生成图形：

```bash
python scripts/generate_flow_diagrams.py
```

## 整体数据流

![teachAgent 整体数据流](teachAgent-overview-flow.png)

整体分为四个区域：

1. **交互与入口**：Web 工作台、CLI 和 FastAPI。
2. **在线 RAG 问答**：RAGService、LangGraph、SSE、MySQL 和 ChatOpenAI。
3. **知识入库**：MinerU、LangChain Loader/Splitter、BGE Embedding、Milvus 和 BM25。
4. **质量评估**：QA 历史、自动样本、测试集、RAGAS 和评估记录。

## LangGraph 状态机与 LLM 调用

![LangGraph 状态机](teachAgent-langgraph-flow.png)

### LangGraph 节点

| 节点 | 主要职责 | 写入状态 |
| --- | --- | --- |
| `classify` | 识别教育/非教育意图并判断 `simple`、`medium`、`complex` 复杂度 | `intent`、`complexity` |
| `retrieve` | 选择直接、多查询或问题拆解策略，召回候选片段 | `retrieved_docs`、`sub_queries`、`retrieval_latency_ms` |
| `rerank` | 单阶段 CrossEncoder 重排；复杂问题执行子问题感知重排 | `retrieved_docs`、`reranker_available`、`rerank_latency_ms` |
| `retrieval_gate` | 根据重排分数和子问题覆盖度决定接受、重试或拒答 | `retrieval_metrics`、`retrieval_decision`、`retrieval_attempts` |
| `retry_planner` | 根据失败原因选择 query variants、HyDE、Step-Back 或 `complex_repair` | `retry_count`、`retrieval_plan` |
| `generate` | 普通问题流式生成；复杂问题生成子答案并合成最终回答 | `answer`、裁剪后的 `retrieved_docs` |
| `abstain` | 低置信检索直接拒答，不调用回答 LLM | `answer`、`abstain_reason` |
| `chitchat` | 非教育问题使用 LLM 流式回复，不检索知识库 | `answer` |
| `finalize` | 将本轮用户问题和回答追加到会话历史 | `conversation_history` |

### LangGraph 边

```text
START
  -> classify
     -> retrieve                  [intent == educational]
     -> chitchat                  [intent != educational]

retrieve
  -> rerank
  -> retrieval_gate
     -> generate                  [quality_passed / observe]
     -> retry_planner             [retry_count < max_retries]
     -> abstain                   [retry exhausted / reranker unavailable + enforce]

retry_planner
  -> retrieve                     [corrective RAG loop]

generate
  -> finalize

abstain
  -> finalize

chitchat
  -> finalize

finalize
  -> END
```

`classify` 的路由条件是 `state["intent"] == "educational"`。`retrieval_gate` 的路由条件是 `state["retrieval_decision"]["action"]`，允许值为 `accept`、`retry`、`abstain`。

### 检索策略

| 复杂度 | 初始策略 | 行为 |
| --- | --- | --- |
| `simple` | `direct` | 原问题直接执行 Milvus + BM25 混合检索 |
| `medium` | `multi_query` | LLM 生成多个查询变体，各路检索后 RRF 融合 |
| `complex` | `decomposition` | LLM 拆成最多 4 个子问题，分别检索并合并 |
| 重试第 1 次 | `query_variants` | 生成最多 3 个新查询，扩大召回 |
| 后续重试 | `hyde` / `step_back` | 根据门控原因生成假设答案或更抽象问题 |
| 复杂重试 | `complex_repair` | 按缺证据的子问题分别使用 direct、HyDE、Step-Back 或 variants |

### 混合召回与重排

1. 查询文本经过 BGE Embedding。
2. Milvus Lite 执行 COSINE 稠密检索。
3. 本地 BM25 执行稀疏检索。
4. RRF 根据两路排名融合候选。
5. CrossEncoder 对 `(query, chunk)` 打分并 sigmoid 归一化为 `rerank_score`。
6. 门控只使用 `rerank_score` 判断质量，不把 RRF 分数当成质量分。
7. 复杂问题按 `source_sub_query` 检查每个子问题是否覆盖。

### RAGState

```text
query, subject, grade, session_id
intent, complexity
retrieved_docs, sub_queries, answer
retry_count, max_retries, retrieval_plan, retrieval_attempts
retrieval_metrics, retrieval_decision, abstain_reason
retrieval_latency_ms, rerank_latency_ms, reranker_available
conversation_history, _queue_id
```

向量库、重排器和图对象通过闭包注入，不写入可序列化的 Graph State。`MemorySaver` 以 `session_id` 作为 `thread_id` 保存会话 checkpoint。

## LangChain 与 LangGraph 的职责

| 组件 | 项目中承担的工作 |
| --- | --- |
| `langgraph.graph.StateGraph/END` | 定义节点、条件边、循环和结束节点 |
| `langgraph.checkpoint.memory.MemorySaver` | 按 `thread_id` 保存会话 checkpoint |
| `langchain-openai.ChatOpenAI` | 统一调用 DeepSeek 或其他 OpenAI 兼容模型 |
| `langchain-core.messages` | 构造 `SystemMessage`、`HumanMessage`、`AIMessage` |
| `langchain-community` | HuggingFace BGE Embedding 和 PDF/Markdown/TXT Loader |
| `langchain-text-splitters` | 递归、Markdown、语义和结构化切片 |

LangGraph 负责控制流程；具体模型和文档工具由 LangChain 封装。`CrossEncoder` 和 `BM25` 是本地组件，不是 Chat LLM。

## 大模型调用矩阵

| 调用点 | 触发条件 | 参数 | 输入 | 输出与去向 |
| --- | --- | --- | --- | --- |
| LLM 意图兜底 | 关键词未命中 | ChatOpenAI，`temperature=0`，`max_tokens=128`，3 秒 | 用户问题 + 意图类别 | `intent`，进入 classify 路由 |
| LLM 复杂度兜底 | 规则返回 `medium` 或关键词冲突 | ChatOpenAI structured output，`temperature=0`，`max_tokens=256`，10 秒 | 用户问题 | `simple/medium/complex` |
| 多查询改写 | `medium` 初始检索 | ChatOpenAI，`temperature=0.3`，`max_tokens=1024`，10 秒 | 原问题，默认 4 个 variants | 查询列表，逐项混合检索 |
| 问题拆解 | `complex` 初始检索 | 同上，最多 4 个子问题 | 原问题 | `sub_queries` |
| HyDE | 无相关候选或重试计划选择 HyDE | 同上 | 当前问题或子问题 | 假设答案文本，用于向量检索 |
| Step-Back | 有候选但 top1 较低或重试选择 Step-Back | 同上 | 当前问题或子问题 | 更抽象的检索问题 |
| 普通回答流 | 门控 `accept` 且非复杂合成路径 | ChatOpenAI stream，`temperature=0.3`，`max_tokens=2048`，120 秒 | Top-K context + 历史 + 问题 | token 流 → SSE |
| 闲聊回答 | `intent != educational` | ChatOpenAI stream，同一模型配置 | 历史和问题，无检索上下文 | token 流 → SSE |
| 子答案生成 | `complex + sub_queries >= 2` | `asyncio.gather` 并行调用，`temperature=0.2`，每条 `max_tokens=512` | 单子问题 + 所属 context | 子问题答案列表 |
| 最终合成 | 多个子答案已生成 | `temperature=0.3`，`max_tokens=4096`，120 秒 | 原问题、子答案、最终 context | 合成回答 → SSE |
| 普通生成兜底 | 合成失败 | `temperature=0.3`，`max_tokens=2048` | 原问题 + context | 普通回答 |
| 测试集生成 | `evaluation/cli.py generate/export` | ChatOpenAI，`temperature=0.7`，`max_tokens=2048`，120 秒 | 文档片段或 QA 历史 | question + ground_truth |
| RAGAS 指标判分 | 运行评估 | 原生 `OpenAI` client → `ragas.llms.llm_factory`，`max_tokens=8192` | question/answer/contexts/reference | Faithfulness、Relevancy、Context 分数 |

RAGAS 使用原生 `OpenAI` 客户端封装，而不是 `ChatOpenAI`；其余业务 LLM 调用统一经过 `core/llm.py` 的 `get_chat_model()`。

## 文档入库与评估闭环

### MinerU / LangChain 入库

```text
上传 PDF / JSON / MD / TXT 或 SQL 数据
  -> DocumentService 保存原件并写入 MySQL documents(status=processing)
  -> strategy=mineru 且输入为 PDF
       -> MinerU CLI
       -> middle_json.json / Markdown / images / ZIP
       -> split_mineru_file
     strategy!=mineru
       -> LangChain Loader
       -> CleaningPipeline
       -> LangChain TextSplitter / TextbookChunker
  -> BGE Embedding
  -> Milvus 稠密向量
  -> 重建 BM25 稀疏索引
  -> MySQL documents(status=completed, chunk_count=N)
```

MinerU 保留标题层级、页码、表格、公式和图片 block；LangChain 负责通用文档加载和切片。SQL 导入走 `SQLSourceAdapter → CleaningPipeline → split_documents → vector_store.insert_chunks()`。

文档删除路径为：

```text
DELETE /api/v1/documents/{doc_id}
  -> 删除 uploaded_docs/ 中的原件
  -> 删除 Milvus 中对应向量并重建 BM25
  -> 删除 MySQL documents 记录
```

问答反馈路径为 `POST /api/v1/rag/feedback`，根据 `record_id` 更新 MySQL `qa_records.feedback`。

### 在线问答持久化

```text
Graph finalize
  -> RAGService 计算 references / latency / record_id
  -> MySQL qa_records
  -> 若为教育问题、门控 accept 且有引用
       -> MySQL auto_eval_samples
```

### RAGAS 评估

```text
测试文件 / qa_records / auto_eval_samples / Live RAG answers
  -> EvalDatasetBuilder
  -> RAGASEvaluator
       -> OpenAI-compatible LLM
       -> BGE Embedding
  -> aggregate scores + per-sample scores
  -> MySQL evaluation_records
```

### 检索评估

```text
检索标注集 question + relevant_chunk_ids
  -> hybrid_retrieve
  -> CrossEncoder rerank
  -> retrieval_gate
  -> Recall@K / Precision / MRR / nDCG / false accept / false reject
  -> threshold calibration
```

## 关键文件索引

| 文件 | 职责 |
| --- | --- |
| `core/graph.py` | LangGraph 节点、条件边和编译 |
| `core/state.py` | `RAGState` |
| `core/nodes/query_classifier.py` | 意图和复杂度分类 |
| `core/nodes/retriever.py` | 检索策略、重试计划和复杂修复 |
| `core/nodes/generator.py` | 普通生成、子答案和最终合成 |
| `core/nodes/chitchat.py` | 闲聊 LLM |
| `core/llm.py` | ChatOpenAI 工厂 |
| `core/vectorestore.py` | Milvus + BM25 + RRF |
| `core/reranker.py` | CrossEncoder 重排 |
| `core/retrieval_quality.py` | 在线质量门控 |
| `services/rag_service.py` | 会话、SSE、MySQL 持久化 |
| `ingestion/pipeline.py` | MinerU/LangChain 入库流水线 |
| `evaluation/pipeline.py` | RAGAS 评估流程 |
