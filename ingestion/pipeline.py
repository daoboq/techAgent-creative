"""知识库构建流水线：文档加载 → 数据清洗 → 切片 → 向量化 → 入库"""

import os
import uuid
import time

from langchain_core.documents import Document as LCDocument

from ingestion.loader import load_document
from ingestion.chunker import split_documents
from ingestion.mineru import split_mineru_file
from ingestion.textbook_chunker import extract_textbook_outline
from ingestion.cleaner import (
    CleaningPipeline,
    FileSourceAdapter,
    SQLSourceAdapter,
    CleanStats,
    pre_split_docs,
)
from core.vectorestore import K12VectorStore
from services.mineru_converter import MineruConverter
from utils.logger import logger


class IngestionPipeline:
    """文档知识入库流水线。

    对外提供两类入口：
    - process_file(): 处理上传的 PDF、Markdown、TXT 或 MinerU 结构化文件。
    - process_sql(): 处理 SQL 查询结果。

    两类入口最终都会生成统一的 chunk 字典，并交给 K12VectorStore
    完成 Embedding、Milvus 稠密向量写入和 BM25 索引重建。
    """

    def __init__(self, vector_store: K12VectorStore):
        # 向量库在应用启动时创建并通过构造器注入，避免每个文件重复初始化模型。
        self.vector_store = vector_store

    def process_file(
            self,
            file_path: str,
            subject: str = "",
            grade: str = "",
            chapter: str = "",
            strategy: str = "recursive",
            doc_id: str | None = None,
    ) -> dict:
        """
        处理单个文件：加载 → 清洗 → 切片 → 入库

        返回处理结果统计。
        """
        start_time = time.time()
        # file_path 是已保存到 uploaded_docs/ 的文件路径；file_name 用于保留
        # 用户上传时的原始文件名，不包含 doc_id 前缀。
        file_name = os.path.basename(file_path)
        logger.info(f"========== 开始处理文件: {file_name} ==========")

        # 1. 加载文档
        try:
            if strategy == "mineru":
                # MinerU 分支：
                # - PDF 先调用外部 MinerU，得到 middle_json.json 或 Markdown；
                # - JSON/Markdown 已是结构化输入，不再经过通用 CleaningPipeline；
                # - split_mineru_file 会处理标题、页码、表格、公式和图片 block。
                structured_path = file_path
                conversion = None
                if os.path.splitext(file_path)[1].lower() == ".pdf":
                    # PDF 转换产物位于 MINERU_OUTPUT_DIR/<doc_id>/。
                    conversion = MineruConverter().convert_pdf(
                        file_path,
                        doc_id=doc_id,
                    )
                    # 优先使用信息更完整的 middle_json，其次使用 Markdown。
                    structured_path = (
                        conversion["middle_json_path"]
                        or conversion["markdown_path"]
                    )
                chunks = split_mineru_file(
                    structured_path,
                    subject=subject,
                    grade=grade,
                    chapter=chapter,
                    doc_id=doc_id,
                    source_file=file_name,
                    # 自动转换时来源类型为 pdf；直接上传 JSON/MD 时由工具推断。
                    source_type="pdf" if conversion else None,
                )
                # 向量化、Milvus 写入和 BM25 重建由向量库统一完成。
                ids = self.vector_store.insert_chunks(chunks)
                result = {
                    "status": "success",
                    "file": file_name,
                    "chunk_count": len(chunks),
                    "inserted_ids": len(ids),
                    "elapsed_seconds": round(time.time() - start_time, 2),
                }
                if conversion:
                    # 将 MinerU 的中间产物路径带回上层，便于审计和排障。
                    result["mineru"] = conversion
                return result

            # 非 MinerU 文件使用 LangChain Loader 加载为 Document 列表。
            docs = load_document(file_path)
            logger.info(f"文档加载完成: {len(docs)} 页/段")
        except Exception as e:
            # 加载失败时不继续清洗，直接向上层返回结构化错误。
            logger.error(f"文档加载失败: {e}")
            return {"status": "error", "message": str(e), "file": file_name}

        # textbook 策略需要先从未清洗的原始文档识别章节目录，再把 outline
        # 传给切片器，避免清洗过程破坏标题结构。
        outline = (
            extract_textbook_outline(docs)
            if strategy == "textbook"
            else None
        )

        # 2. 数据清洗
        try:
            # 去掉扩展名前的点，例如 .pdf -> pdf，用于选择清洗规则。
            source_type = os.path.splitext(file_path)[1].lstrip(".")
            # _clean_file_docs 内部执行预分割、规范化、去噪、结构修复、
            # 去重、质量过滤，并转换回 LangChain Document。
            docs = self._clean_file_docs(docs, file_path, source_type)
            logger.info(f"数据清洗完成: {len(docs)} 条有效记录")
        except Exception as e:
            logger.error(f"数据清洗失败: {e}")
            return {"status": "error", "message": str(e), "file": file_name}

        if not docs:
            # 全部内容被过滤属于正常结束，但需要返回 0 切片统计，
            # 不能误判为系统异常。
            logger.warning("清洗后无有效数据")
            return {
                "status": "success",
                "file": file_name,
                "chunk_count": 0,
                "inserted_ids": 0,
                "elapsed_seconds": round(time.time() - start_time, 2),
                "clean_stats": {"input": 0, "output": 0, "message": "所有数据被过滤"},
            }

        # 3. 切片
        try:
            # split_documents 根据 strategy 选择 recursive、markdown、
            # semantic 或 textbook 切片实现。
            chunks = split_documents(
                docs,
                subject=subject,
                grade=grade,
                chapter=chapter,
                strategy=strategy,
                doc_id=doc_id,
                outline=outline,
            )
            logger.info(f"文档切片完成: {len(chunks)} 个切片")
        except Exception as e:
            logger.error(f"文档切片失败: {e}")
            return {"status": "error", "message": str(e), "file": file_name}

        # 4. 向量化 + 入库
        try:
            # 向量库会批量执行 Embedding，写入 Milvus，并从 Milvus
            # 当前数据重建内存中的 BM25 索引。
            ids = self.vector_store.insert_chunks(chunks)
            elapsed = time.time() - start_time
            logger.info(f"文件处理完成: {file_name}, 耗时: {elapsed:.2f}s, 入库: {len(ids)} 条")
            return {
                "status": "success",
                "file": file_name,
                "chunk_count": len(chunks),
                "inserted_ids": len(ids),
                "elapsed_seconds": round(elapsed, 2),
            }
        except Exception as e:
            logger.error(f"向量入库失败: {e}")
            return {"status": "error", "message": str(e), "file": file_name}

    def process_sql(
            self,
            adapter: SQLSourceAdapter,
            subject: str = "",
            grade: str = "",
            chapter: str = "",
            strategy: str = "recursive",
    ) -> dict:
        """
        处理 SQL 数据导入：连接数据库 → 流式读取 → 行转文本 → 清洗 → 切片 → 入库

        参数:
            adapter: SQLSourceAdapter（已配置好连接参数和字段映射）
            subject: 学科
            grade: 年级
            chapter: 章节
            strategy: 切片策略

        返回处理结果统计。
        """
        start_time = time.time()
        table_name = adapter.table_name
        logger.info(f"========== 开始处理 SQL 数据: {table_name} ==========")

        # 1. 流式读取 + 清洗
        cleaner = CleaningPipeline()
        # SQLSourceAdapter.stream_rows() 是生成器，按主键游标分批读取，
        # 避免一次性把整张表加载进内存。
        clean_results, stats = cleaner.clean_batch(
            adapter.stream_rows(),
            source_type="mysql",
            source_id=table_name,
        )
        logger.info(f"SQL 清洗完成: input={stats.input_count}, output={stats.output_count}")

        if not clean_results:
            # 查询结果为空或全部被清洗规则过滤时，返回正常但零切片的结果。
            return {
                "status": "success",
                "table": table_name,
                "chunk_count": 0,
                "inserted_ids": 0,
                "elapsed_seconds": round(time.time() - start_time, 2),
                "clean_stats": {
                    "input_count": stats.input_count,
                    "output_count": 0,
                    "dropped_count": stats.dropped_count,
                    "dedup_count": stats.dedup_count,
                },
            }

        # 2. 转为 langchain Document
        # 后续切片器统一接收 LangChain Document，因此把 CleanRecord
        # 转回 Document，并保留清洗 ID 和源表等元数据。
        docs = [
            LCDocument(
                page_content=r.content,
                metadata={
                    "source_file": table_name,
                    "file_type": "mysql",
                    "clean_id": r.id,
                    **r.metadata,
                },
            )
            for r in clean_results
        ]

        # 3. 切片
        try:
            # SQL 数据通常没有 PDF 目录上下文，默认使用 recursive 切片；
            # 若指定 textbook，则由切片器基于文档内容执行结构识别。
            chunks = split_documents(
                docs,
                subject=subject,
                grade=grade,
                chapter=chapter,
                strategy=strategy,
            )
            logger.info(f"SQL 切片完成: {len(chunks)} 个切片")
        except Exception as e:
            logger.error(f"SQL 切片失败: {e}")
            return {"status": "error", "message": str(e), "table": table_name}

        # 4. 向量化 + 入库
        try:
            # 与文件入库共用同一套向量化和存储逻辑。
            ids = self.vector_store.insert_chunks(chunks)
            elapsed = time.time() - start_time
            logger.info(f"SQL 处理完成: {table_name}, 耗时: {elapsed:.2f}s, 入库: {len(ids)} 条")
            return {
                "status": "success",
                "table": table_name,
                "chunk_count": len(chunks),
                "inserted_ids": len(ids),
                "elapsed_seconds": round(elapsed, 2),
                "clean_stats": {
                    "input_count": stats.input_count,
                    "output_count": stats.output_count,
                    "dropped_count": stats.dropped_count,
                    "dedup_count": stats.dedup_count,
                    "elapsed_ms": stats.elapsed_ms,
                },
            }
        except Exception as e:
            logger.error(f"向量入库失败: {e}")
            return {"status": "error", "message": str(e), "table": table_name}

    def _clean_file_docs(
            self,
            docs: list,
            file_path: str,
            source_type: str,
    ) -> list:
        """对加载后的文档执行清洗，返回清洗后的 langchain Document 列表"""
        cleaner = CleaningPipeline()
        source_id = os.path.basename(file_path)

        # 预分割：将大 Document 按段落边界拆小，提升清洗质量和性能
        # 避免整本书或超长 PDF 页面作为单条记录进入清洗器。
        docs = pre_split_docs(docs)

        # FileSourceAdapter 把 LangChain Document 转成统一 CleanRecord 输入；
        # 页码、来源文件等元数据会保留到清洗结果中。
        records = FileSourceAdapter.doc_to_records(docs)

        clean_results, stats = cleaner.clean_batch(
            records,
            source_type=source_type,
            source_id=source_id,
            file_name=source_id,
        )

        # 转回 langchain Document
        cleaned_docs = []
        for r in clean_results:
            # 显式保留后续检索、引用和评估需要的元数据；其余清洗元数据
            # 原样合并，避免清洗环节扩展的新字段丢失。
            cleaned_docs.append(
                LCDocument(
                    page_content=r.content,
                    metadata={
                        "source_file": source_id,
                        "file_type": source_type,
                        "clean_id": r.id,
                        "content_hash": r.metadata.get("content_hash", ""),
                        "quality_score": r.metadata.get("quality_score", 0.0),
                        "page": r.metadata.get("page", 0),
                        **{k: v for k, v in r.metadata.items()
                           if k not in ("content_hash", "quality_score", "page")},
                    },
                )
            )
        return cleaned_docs
