"""RAG 问答服务：通过 LangGraph 工作流编排问答流程。

该模块是 API/CLI 与 RAG 工作流之间的服务层，主要负责：

1. 解析或生成会话 ID，并按会话加载 LangGraph 检查点；
2. 构造工作流所需的初始状态，调用非流式或流式问答；
3. 将检索结果转换为前端可直接消费的引用结构；
4. 保存问答历史，并将满足条件的问答沉淀为自动评估样本。
"""

import time
import json
import asyncio
import uuid
from typing import AsyncGenerator, Any

from config import settings
from core.state import RAGState
from core.stream_queue import stream_queues
from core.vectorestore import K12VectorStore
from models.db_models import AutoEvalSample, QARecord, get_session_maker
from utils.logger import logger


def format_references(docs: list[dict]) -> list[dict]:
    """将检索结果格式化为前端兼容的引用结构。

    输出引用时重新生成从 1 开始的连续序号，避免把内部 chunk 顺序直接暴露
    给前端。正文只保留前 200 个字符，以控制 SSE 响应体和页面渲染成本。
    """
    references = []
    for doc in docs:
        reference = {
            "index": len(references) + 1,
            "chunk_id": doc.get("id"),
            "text": doc.get("text", "")[:200],
            "source_file": doc.get("source_file") or doc.get("doc_id") or "未知来源",
            "page": doc.get("page", 0),
            "chapter": doc.get("chapter", ""),
            # 优先使用更精确的重排分数，其次使用融合分数，最后回退到原始检索分数。
            "score": round(
                doc.get("rerank_score", doc.get("fusion_score", doc.get("score", 0))),
                4,
            ),
            "subject": doc.get("subject", ""),
            "grade": doc.get("grade", ""),
        }
        reference["source"] = doc.get("doc_id", "")
        references.append(reference)
    return references


# 自动评估只采集成功回答；统一的拒答前缀用于识别检索门控产生的保守回答。
ABSTAIN_PREFIX = "抱歉，我暂时没有检索到足够可靠的资料"


class RAGService:
    """RAG 问答服务，所有问答流程均通过 LangGraph 工作流编排。"""

    def __init__(self, vector_store: K12VectorStore, rag_graph: Any):
        self.vector_store = vector_store
        self.rag_graph = rag_graph

    @staticmethod
    def resolve_session_id(session_id: str | None, user_id: str | None) -> str:
        """优先使用显式会话 ID；旧客户端没有 session_id 时回退到 user_id。"""
        return session_id or user_id or str(uuid.uuid4())

    def _build_initial_state(
        self,
        query: str,
        subject: str | None,
        grade: str | None,
        session_id: str,
    ) -> dict:
        """创建每轮问答的初始状态。

        LangGraph 会在此状态上逐步补充意图、检索计划、候选文档、回答和
        检索质量指标。显式初始化所有字段，可避免不同分支读取到缺失键。
        """
        return {
            # 请求输入与元数据。
            "query": query,
            "subject": subject,
            "grade": grade,
            "session_id": session_id,

            # 工作流中间状态。
            "intent": "",
            "complexity": "",
            "retrieved_docs": [],
            "answer": "",
            "retry_count": 0,
            "max_retries": settings.MAX_RETRIES,

            # 检索策略、尝试轨迹与门控结果。
            "retrieval_plan": {"strategy": "initial", "queries": [query]},
            "retrieval_attempts": [],
            "retrieval_metrics": {},
            "retrieval_decision": {},
            "evidence_requirement": "",
            "abstain_reason": "",
            "sub_queries": [],

            # 流式模式下由 ask_stream 写入 token 队列 ID。
            "_queue_id": "",
        }

    async def ask(
        self,
        query: str,
        subject: str | None = None,
        grade: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        stream: bool = False,
    ) -> dict:
        """
        执行 RAG 问答流程（非流式）。

        通过 LangGraph 工作流完成意图识别 → 检索 → 生成 → 评估 → 纠错。
        调用方会等待完整结果返回，适合 CLI、批量任务和非 SSE 的 REST 请求。
        """
        start_time = time.time()
        logger.info(f"========== RAG 问答开始 ==========")
        logger.info(f"问题: {query[:100]}")
        logger.info(f"过滤条件: subject={subject}, grade={grade}, user_id={user_id}")

        # session_id 同时作为 LangGraph thread_id，用于恢复该会话的多轮历史。
        session_id = self.resolve_session_id(session_id, user_id)
        logger.info("会话解析完成: session_id=%s", session_id)
        initial_state = self._build_initial_state(query, subject, grade, session_id)
        config = {"configurable": {"thread_id": session_id}}

        try:
            # ainvoke 返回工作流结束时的完整状态，而不是单个节点的输出。
            final_state = await self.rag_graph.ainvoke(initial_state, config)
        except Exception as e:
            logger.error(f"RAG 工作流执行失败: {e}")
            return {
                "answer": f"抱歉，回答生成过程中出现错误: {str(e)}",
                "references": [],
                "latency_ms": int((time.time() - start_time) * 1000),
                "complexity": "",
                "session_id": session_id,
            }

        elapsed = int((time.time() - start_time) * 1000)
        logger.info(
            "RAG 流程完成: latency_ms=%d, decision=%s, references=%d",
            elapsed,
            final_state.get("retrieval_decision", {}).get("action", "n/a"),
            len(final_state.get("retrieved_docs", [])),
        )

        references = format_references(final_state.get("retrieved_docs", []))

        answer = final_state.get("answer", "抱歉，暂时无法回答该问题。")

        # 未传 user_id 时跳过业务历史；持久化失败也不能覆盖已经生成的回答。
        record_id = None
        if user_id:
            try:
                record_id = await self._save_qa_record(
                    user_id=user_id,
                    query=query,
                    answer=answer,
                    subject=subject or "",
                    grade=grade or "",
                    complexity=final_state.get("complexity", "medium"),
                    retrieved_chunks=references[:5],
                    latency_ms=elapsed,
                )
            except Exception as e:
                logger.warning(f"保存问答记录失败: {e}")

        await self._maybe_save_auto_eval_sample(
            query=query,
            answer=answer,
            references=references,
            final_state=final_state,
            subject=subject,
            grade=grade,
            user_id=user_id,
            session_id=session_id,
            qa_record_id=record_id,
            latency_ms=elapsed,
        )

        logger.info(f"========== RAG 问答结束 ==========")

        return {
            "answer": answer,
            "references": references,
            "latency_ms": elapsed,
            "complexity": final_state.get("complexity", "medium"),
            "record_id": record_id,
            "session_id": session_id,
        }

    async def ask_stream(
        self,
        query: str,
        subject: str | None = None,
        grade: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> AsyncGenerator[bytes, None]:
        """
        流式 RAG 问答，通过 LangGraph 工作流编排，以 SSE 格式逐事件产出。

        通过 asyncio.Queue 在 graph 节点与服务之间传递 token，
        实现边生成边推送的流式效果，同时 graph 全流程在后台运行。

        event: status  → 状态更新
        event: token   → 回答片段
        event: error   → 工作流异常提示
        event: done    → 完成（含完整回答及引用元数据）

        ``done`` 事件始终在最后发送，客户端可用它替换流式拼接出的临时回答，
        并以其中的 references、latency_ms 和 record_id 更新页面状态。
        """
        start_time = time.time()
        logger.info(f"========== RAG 流式问答开始 ==========")
        logger.info(f"问题: {query[:100]}")
        logger.info(f"过滤条件: subject={subject}, grade={grade}")

        def _sse(event: str, data: dict) -> bytes:
            """按 SSE 协议编码一个事件；JSON 保留中文，避免前端显示转义字符。"""
            payload = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            return payload.encode("utf-8")

        # 队列通过全局注册表按 ID 传递，避免 Queue 直接放入 LangGraph state
        # 后被检查点/深拷贝，导致生产者与消费者持有不同实例。
        queue_id, stream_queue = stream_queues.create()

        session_id = self.resolve_session_id(session_id, user_id)
        logger.info("流式会话解析完成: session_id=%s, queue_id=%s", session_id, queue_id)
        initial_state = self._build_initial_state(query, subject, grade, session_id)
        initial_state["_queue_id"] = queue_id
        config = {"configurable": {"thread_id": session_id}}

        full_answer = ""
        final_state = {}
        graph_error = None

        async def _run_graph():
            """后台运行 LangGraph 工作流，并保留最后一个完整状态快照。"""
            nonlocal final_state, graph_error
            try:
                # values 模式每步都会返回累计后的完整状态，需等待流结束后再使用。
                async for state in self.rag_graph.astream(
                    initial_state, config, stream_mode="values"
                ):
                    final_state = state
            except Exception as e:
                graph_error = e
                logger.error(f"RAG 后台工作流异常: {e}")
            finally:
                # None 是流的结束哨兵，确保消费循环不会永久阻塞。
                await stream_queues.close(queue_id)

        # 图任务负责生产和关闭队列；当前生成器负责消费并实时推送 SSE。
        graph_task = asyncio.create_task(_run_graph())

        try:
            # 先发送初始状态
            yield _sse("status", {
                "status": "classifying",
                "message": "正在分析问题...",
            })

            # 从队列中读取 token，直到收到 None 标记
            while True:
                token = await stream_queue.get()
                if token is None:
                    break
                full_answer += token
                # 首次收到 token 时切换到“生成中”，后续 token 不再重复发送状态。
                if len(full_answer) == len(token):
                    yield _sse("status", {
                        "status": "generating",
                        "message": "正在生成回答...",
                    })
                yield _sse("token", {"token": token})

            # 等待 graph 完全结束
            await graph_task

        except asyncio.CancelledError:
            # 浏览器断开或客户端取消时，同时停止后台图，避免继续消耗模型资源。
            graph_task.cancel()
            logger.warning("流式请求被取消")
            return
        finally:
            # 无论正常结束还是取消，都释放全局队列注册项。
            stream_queues.remove(queue_id)

        # 不同分支的最终回答来源不同：异常使用已输出内容，闲聊无引用，
        # 知识问答则使用图状态中的完整回答和检索结果。
        if graph_error:
            if not full_answer:
                full_answer = "抱歉，回答生成过程中出现错误，请稍后重试。"
            final_answer = full_answer
            references = []
            final_complexity = ""
        elif final_state.get("intent") == "chitchat":
            final_answer = final_state.get("answer", full_answer)
            references = []
            final_complexity = "simple"
        else:
            final_answer = final_state.get("answer", full_answer)
            references = format_references(final_state.get("retrieved_docs", []))
            final_complexity = final_state.get("complexity", "medium")

        elapsed = int((time.time() - start_time) * 1000)

        # 流结束后再统一持久化，确保记录的是最终回答而非中途不完整文本。
        record_id = None
        if user_id:
            try:
                record_id = await self._save_qa_record(
                    user_id=user_id,
                    query=query,
                    answer=final_answer,
                    subject=subject or "",
                    grade=grade or "",
                    complexity=final_complexity,
                    retrieved_chunks=references[:5],
                    latency_ms=elapsed,
                )
            except Exception as e:
                logger.warning(f"保存问答记录失败: {e}")

        if not graph_error:
            # 仅成功完成的 RAG 问答才可能进入自动评估样本集。
            await self._maybe_save_auto_eval_sample(
                query=query,
                answer=final_answer,
                references=references,
                final_state=final_state,
                subject=subject,
                grade=grade,
                user_id=user_id,
                session_id=session_id,
                qa_record_id=record_id,
                latency_ms=elapsed,
            )

        logger.info(f"========== RAG 流式问答结束 (耗时: {elapsed}ms) ==========")
        if graph_error:
            yield _sse("error", {
                "status": "error",
                "message": "回答生成过程中出现错误，请稍后重试。",
            })
        yield _sse("done", {
            "answer": final_answer,
            "references": references,
            "latency_ms": elapsed,
            "complexity": final_complexity,
            "record_id": record_id,
            "session_id": session_id,
        })

    async def _save_qa_record(
        self,
        user_id: str,
        query: str,
        answer: str,
        subject: str,
        grade: str,
        complexity: str,
        retrieved_chunks: list,
        latency_ms: int,
    ):
        """保存问答记录到数据库，并返回新记录 ID。"""
        session_maker = get_session_maker()
        async with session_maker() as session:
            record = QARecord(
                user_id=user_id,
                query=query,
                answer=answer,
                subject=subject,
                grade=grade,
                complexity=complexity,
                retrieved_chunks=retrieved_chunks,
                latency_ms=latency_ms,
            )
            session.add(record)
            await session.commit()
            logger.debug(f"问答记录已保存: {record.id}")
            return record.id

    @staticmethod
    def _should_capture_auto_eval_sample(
        *,
        answer: str,
        references: list[dict],
        final_state: dict,
    ) -> bool:
        """判断本轮问答是否可沉淀为自动评估样本。

        样本必须来自已接受检索结果的教育类问题，且回答非空、不是拒答，
        以保证自动评估数据具有可用的上下文和参考答案。
        """
        if final_state.get("intent") != "educational":
            return False
        if final_state.get("retrieval_decision", {}).get("action") != "accept":
            return False
        if not answer or answer.startswith(ABSTAIN_PREFIX):
            return False
        return any(ref.get("text") for ref in references)

    async def _maybe_save_auto_eval_sample(
        self,
        *,
        query: str,
        answer: str,
        references: list[dict],
        final_state: dict,
        subject: str | None,
        grade: str | None,
        user_id: str | None,
        session_id: str,
        qa_record_id: str | None,
        latency_ms: int,
    ) -> str | None:
        """将成功 RAG 问答沉淀为自动评估样本，失败不影响用户请求。

        除问题和回答外，同时保存检索上下文、门控决策、指标与尝试轨迹，
        便于后续评估问题、复现检索效果并定位质量回退。
        """
        if not self._should_capture_auto_eval_sample(
            answer=answer,
            references=references,
            final_state=final_state,
        ):
            return None

        contexts = [ref.get("text", "") for ref in references if ref.get("text")]
        try:
            session_maker = get_session_maker()
            async with session_maker() as session:
                sample = AutoEvalSample(
                    question=query,
                    answer=answer,
                    contexts=contexts,
                    subject=subject or "",
                    grade=grade or "",
                    complexity=final_state.get("complexity", "medium"),
                    session_id=session_id,
                    user_id=user_id,
                    qa_record_id=qa_record_id,
                    reference_count=len(contexts),
                    retrieval_decision=final_state.get("retrieval_decision", {}),
                    retrieval_metrics=final_state.get("retrieval_metrics", {}),
                    retrieval_attempts=final_state.get("retrieval_attempts", []),
                    latency_ms=latency_ms,
                )
                session.add(sample)
                await session.commit()
                logger.info("自动评估样本已保存: id=%s, references=%d", sample.id, len(contexts))
                return sample.id
        except Exception as e:
            logger.warning("保存自动评估样本失败: %s", e)
            return None
