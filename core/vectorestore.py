import re

import numpy as np
from pymilvus import MilvusClient, DataType
from rank_bm25 import BM25Okapi
from core.embeddings import get_embedding_model, get_embedding_dim, embed_texts, embed_query
from utils.logger import logger
from config import settings


_RETRIEVAL_OUTPUT_FIELDS = [
    "id",
    "chunk_text",
    "search_text",
    "doc_id",
    "subject",
    "grade",
    "chapter",
    "knowledge_point",
    "chunk_type",
    "unit",
    "section_path",
    "textbook_profile",
    "node_id",
    "node_type",
    "role",
    "bundle_id",
    "parent_id",
    "parse_status",
    "visual_status",
    "visual_description",
    "reference_status",
    "raw_content",
    "image_path",
    "source_file",
    "file_type",
    "page",
]

_EXTRA_RETRIEVAL_DEFAULTS = {
    "textbook_profile": "language",
    "node_id": "",
    "node_type": "text",
    "role": "concept",
    "bundle_id": "",
    "parent_id": "",
    "search_text": "",
    "parse_status": "ok",
    "visual_status": "",
    "visual_description": "",
    "reference_status": "",
    "raw_content": "",
    "image_path": "",
}


def _extra_retrieval_fields(row: dict) -> dict:
    return {
        key: row.get(key) if row.get(key) is not None else default
        for key, default in _EXTRA_RETRIEVAL_DEFAULTS.items()
    }


class K12VectorStore:
    """
    K12 混合向量存储：
    - 稠密检索：Milvus（ANN 搜索）
    - 稀疏检索：本地 BM25（关键词搜索）
    - 融合策略：RRF（倒数排名融合）
    """

    def __init__(self):
        self.embedding_model = get_embedding_model()
        self.embedding_dim = get_embedding_dim()  # 动态获取模型输出维度

        # ---------- Milvus 客户端 ----------
        logger.info(f"初始化 Milvus，服务地址: {settings.MILVUS_URI}")
        self.milvus_client = MilvusClient(
            uri=settings.MILVUS_URI,
            token=settings.MILVUS_TOKEN,
        )
        self._init_collection()

        # ---------- 本地 BM25 组件 ----------
        self.bm25: BM25Okapi | None = None
        self.bm25_docs: list[dict] = []  # 与 BM25 对应的文档列表
        self.bm25_corpus: list[list[str]] = []  # 分词后的语料库
        # 重启后从 Milvus 恢复稀疏索引，避免重启后只剩稠密检索。
        self._rebuild_bm25_index()

        logger.info("K12VectorStore 初始化完成")

    # ==================== Milvus 集合管理 ====================

    def _init_collection(self):
        collection_name = settings.MILVUS_COLLECTION
        if self.milvus_client.has_collection(collection_name):
            logger.info(f"集合 '{collection_name}' 已存在，直接加载")
            self._ensure_index()
            self.milvus_client.load_collection(collection_name)
            return
        logger.info(f"正在创建集合: {collection_name}")
        schema = MilvusClient.create_schema(
            auto_id=True,
            enable_dynamic_field=True,
        )
        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=self.embedding_dim)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("chunk_text", DataType.VARCHAR, max_length=8192)
        schema.add_field("subject", DataType.VARCHAR, max_length=32)
        schema.add_field("grade", DataType.VARCHAR, max_length=32)
        schema.add_field("chapter", DataType.VARCHAR, max_length=128)
        schema.add_field("knowledge_point", DataType.VARCHAR, max_length=128)
        schema.add_field("chunk_type", DataType.VARCHAR, max_length=32)
        self.milvus_client.create_collection(
            collection_name,
            schema=schema,
            consistency_level="Strong",
        )
        # 创建索引（与 create_collection 分开调用，确保生效）
        self._ensure_index()
        self.milvus_client.load_collection(collection_name)
        logger.info(f"集合 '{collection_name}' 创建成功")

    def _ensure_index(self):
        """确保向量字段上有索引。"""
        collection_name = settings.MILVUS_COLLECTION
        logger.info(f"确保索引存在: {collection_name}")

        try:
            existing = self.milvus_client.list_indexes(collection_name)
            if existing:
                logger.info(f"索引已存在: {existing}")
                return
        except ImportError:
            pass
        index_params = self.milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={"nlist": 128},
        )
        self.milvus_client.create_index(collection_name, index_params)
        logger.info("向量索引创建成功")

    def insert_chunks(self, chunks: list[dict]) -> list[int]:
        """
        将切片列表插入向量存储。

        chunks: 每个元素包含 text, doc_id, subject, grade, chapter, knowledge_point, chunk_type
        返回插入的 Milvus ID 列表。
        """
        if not chunks:
            logger.warning("插入的切片列表为空")
            return []
        collection_name = settings.MILVUS_COLLECTION
        logger.info(f"正在插入 {len(chunks)} 个切片到 Milvus")
        # 1. 批量生成向量
        texts = [c.get("search_text") or c["text"] for c in chunks]
        vectors = embed_texts(texts)

        # 2. 准备 Milvus 数据
        milvus_data = []
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            milvus_data.append({
                "vector": vec,
                "doc_id": chunk.get("doc_id", ""),
                "chunk_text": chunk["text"],
                "subject": chunk.get("subject", ""),
                "grade": chunk.get("grade", ""),
                "chapter": chunk.get("chapter", ""),
                "knowledge_point": chunk.get("knowledge_point", ""),
                "chunk_type": chunk.get("chunk_type", "text"),
                "unit": chunk.get("unit", ""),
                "section_path": chunk.get("section_path", ""),
                "textbook_profile": chunk.get("textbook_profile", "language"),
                "node_id": chunk.get("node_id", ""),
                "node_type": chunk.get("node_type", chunk.get("chunk_type", "text")),
                "role": chunk.get("role", "concept"),
                "bundle_id": chunk.get("bundle_id", ""),
                "parent_id": chunk.get("parent_id", ""),
                "search_text": chunk.get("search_text", chunk["text"]),
                "parse_status": chunk.get("parse_status", "ok"),
                "visual_status": chunk.get("visual_status", ""),
                "visual_description": chunk.get("visual_description", ""),
                "reference_status": chunk.get("reference_status", ""),
                "raw_content": chunk.get("raw_content", ""),
                "image_path": chunk.get("image_path", ""),
                "page": chunk.get("page", 0),
                "source_file": chunk.get("source_file", ""),
                "file_type": chunk.get("file_type", ""),
            })
        result = self.milvus_client.insert(
            collection_name=collection_name,
            data=milvus_data,
        )
        ids = result.get("ids", []) if isinstance(result, dict) else list(result or [])
        insert_count = (
            result.get("insert_count", len(ids))
            if isinstance(result, dict)
            else len(ids)
        )
        logger.info("Milvus 插入完成，共 %d 条", insert_count)
        # 4. 同步更新本地 BM25 索引
        self._rebuild_bm25_index()

        return ids

    def replace_document_chunks(self, doc_id: str, chunks: list[dict]) -> list[int]:
        """Replace one document without deleting its old index before inserts succeed."""
        if not chunks:
            raise ValueError("替换切片不能为空")
        if any(chunk.get("doc_id") != doc_id for chunk in chunks):
            raise ValueError("替换切片的 doc_id 必须与目标文档一致")

        collection_name = settings.MILVUS_COLLECTION
        old_rows = self.milvus_client.query(
            collection_name=collection_name,
            filter=f"doc_id == '{doc_id}'",
            output_fields=["id"],
            limit=10000,
        )
        old_ids = [int(row["id"]) for row in old_rows if row.get("id") is not None]
        new_ids = self.insert_chunks(chunks)
        if old_ids:
            try:
                self.milvus_client.delete(
                    collection_name=collection_name,
                    ids=old_ids,
                )
            except Exception:
                self.milvus_client.delete(
                    collection_name=collection_name,
                    ids=new_ids,
                )
                self._rebuild_bm25_index()
                raise
        self._rebuild_bm25_index()
        return new_ids

    def _rebuild_bm25_index(self):
        """
        从 Milvus 中读取所有数据，重建本地 BM25 索引。
        在插入或删除后调用。
        """
        logger.info("正在重建 BM25 索引...")
        collection_name = settings.MILVUS_COLLECTION
        try:
            result = self.milvus_client.query(
                collection_name=collection_name,
                filter="",
                output_fields=_RETRIEVAL_OUTPUT_FIELDS,
                limit=10000,
            )
        except Exception as e:
            logger.warning(f"查询 Milvus 数据失败，BM25 索引可能为空: {e}")
            self.bm25_docs = []
            self.bm25_corpus = []
            self.bm25 = None
            return
        if not result:
            self.bm25_docs = []
            self.bm25_corpus = []
            self.bm25 = None
            logger.info("BM25 索引重建完成，共 0 篇文档（集合为空）")
            return
        self.bm25_docs = result
        self.bm25_corpus = [
            self._tokenize(
                f"{doc.get('chunk_text', '')}\n{doc.get('search_text', '')}"
            )
            for doc in result
        ]
        self.bm25 = BM25Okapi(self.bm25_corpus)
        logger.info(f"BM25 索引重建完成，共 {len(result)} 篇文档")

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """简单中文分词（按字/词切分，实际项目可使用 jieba）"""
        # 简单实现：按空格和标点切分后，再按字符二元组切分
        import re
        tokens = re.findall(r"[\w]+", text)
        result = []
        for token in tokens:
            if len(token) <= 2:
                result.append(token)
            else:
                # 二元组切分，增强中文检索效果
                for i in range(len(token) - 1):
                    result.append(token[i:i + 2])
        return result

    # ==================== 混合检索 ====================

    def hybrid_search(
            self,
            query: str,
            subject: str | None = None,
            grade: str | None = None,
            top_k: int = 5,
    ) -> list[dict]:
        """
        混合检索：稠密向量 + 稀疏 BM25，RRF 融合。

        返回按相关性降序排列的文档列表，每项包含 score 和元数据。
        """
        logger.info(f"混合检索: query='{query[:50]}', subject={subject}, grade={grade}, top_k={top_k}")
        filter_str = self._build_filter_expression(subject, grade)
        logger.info(f"混合检索 filter_str=={filter_str}")

        # 1. 稠密检索（Milvus ANN）
        dense_results = self._dense_search(query, filter_str, top_k)
        logger.debug(f"稠密检索返回 {len(dense_results)} 条结果")

        # 2. 稀疏检索（本地 BM25）
        sparse_results = self._sparse_search(query, subject, grade, top_k)
        logger.debug(f"稀疏检索返回 {len(sparse_results)} 条结果")

        # 3. RRF 融合
        if not dense_results and not sparse_results:
            logger.warning("稠密和稀疏检索均无结果")
            return []
        if not dense_results:
            return sparse_results[:top_k]
        if not sparse_results:
            return dense_results[:top_k]

        fused = self._rrf_fusion(dense_results, sparse_results, top_k)
        logger.info(f"混合检索完成，最终返回 {len(fused)} 条结果")
        return fused

    @staticmethod
    def _build_filter_expression(subject: str | None, grade: str | None) -> str:
        """Build the exact metadata predicate used by Milvus."""
        filters = []
        if subject:
            filters.append(f"subject == '{subject}'")
        if grade:
            filters.append(f"grade == '{grade}'")
        return " and ".join(filters)

    def _dense_search(self, query: str, filter_str: str, top_k: int) -> list[dict]:
        """Milvus 稠密向量 ANN 搜索"""
        query_vec = embed_query(query)
        collection_name = settings.MILVUS_COLLECTION
        results = self.milvus_client.search(
            collection_name=collection_name,
            data=[query_vec],
            filter=filter_str or None,
            limit=top_k,
            output_fields=_RETRIEVAL_OUTPUT_FIELDS,
            search_params={"metric_type": "COSINE", "params": {"nprobe": 10}},
        )
        if not results or not results[0]:
            return []
        docs = []
        for hit in results[0]:
            # Milvus metric_type=COSINE 时，distance 为余弦相似度，越大越相关（通常约 0~1）
            sim = float(hit["distance"])
            docs.append({
                "id": hit["id"],
                "text": hit["entity"]["chunk_text"],
                "score": sim,
                "dense_raw_score": sim,
                "fusion_score": sim,
                "doc_id": hit["entity"].get("doc_id", ""),
                "subject": hit["entity"].get("subject", ""),
                "grade": hit["entity"].get("grade", ""),
                "chapter": hit["entity"].get("chapter", ""),
                "knowledge_point": hit["entity"].get("knowledge_point", ""),
                "chunk_type": hit["entity"].get("chunk_type", "text"),
                "unit": hit["entity"].get("unit", ""),
                "section_path": hit["entity"].get("section_path", ""),
                "source_file": hit["entity"].get("source_file", ""),
                "file_type": hit["entity"].get("file_type", ""),
                "page": hit["entity"].get("page", 0),
                **_extra_retrieval_fields(hit["entity"]),
                "_source": "dense",
            })
        min_sim = settings.DENSE_MIN_SIMILARITY
        if min_sim > 0:
            before = len(docs)
            docs = [d for d in docs if d["score"] >= min_sim]
            logger.info(
                f"稠密检索相似度阈值: min={min_sim:.3f}, 保留 {len(docs)}/{before} 条"
            )
        return docs

    def _sparse_search(
            self,
            query: str,
            subject: str | None,
            grade: str | None,
            top_k: int,
    ) -> list[dict]:
        """本地 BM25 稀疏检索"""
        if not self.bm25 or not self.bm25_docs:
            logger.debug("BM25 索引为空，跳过稀疏检索")
            return []

        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # 排序并取 top_k
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_indices:
            if scores[idx] <= 0:
                continue
            doc = self.bm25_docs[idx]
            # 元数据过滤必须精确相等，避免“十年级”等标签发生跨年级混入。
            if subject and doc.get("subject", "") != subject:
                continue
            if grade and doc.get("grade", "") != grade:
                continue
            results.append({
                "id": doc.get("id", 0),
                "text": doc.get("chunk_text", ""),
                "score": float(scores[idx]),
                "sparse_raw_score": float(scores[idx]),
                "fusion_score": float(scores[idx]),
                "doc_id": doc.get("doc_id", ""),
                "subject": doc.get("subject", ""),
                "grade": doc.get("grade", ""),
                "chapter": doc.get("chapter", ""),
                "knowledge_point": doc.get("knowledge_point", ""),
                "chunk_type": doc.get("chunk_type", "text"),
                "unit": doc.get("unit", ""),
                "section_path": doc.get("section_path", ""),
                "source_file": doc.get("source_file", ""),
                "file_type": doc.get("file_type", ""),
                "page": doc.get("page", 0),
                **_extra_retrieval_fields(doc),
                "_source": "sparse",
            })

        return results

    def search_outline(
        self,
        *,
        unit: str = "",
        subject: str | None = None,
        grade: str | None = None,
        top_k: int = 5,
    ) -> list[dict]:
        """Fetch canonical book/chapter/unit outlines using stable metadata."""
        clauses = ["chunk_type == 'outline'"]
        if subject:
            clauses.append(f"subject == '{subject}'")
        if grade:
            clauses.append(f"grade == '{grade}'")
        rows = self.milvus_client.query(
            collection_name=settings.MILVUS_COLLECTION,
            filter=" and ".join(clauses),
            output_fields=_RETRIEVAL_OUTPUT_FIELDS,
            limit=max(200, top_k),
        )
        compact_unit = re.sub(r"\s+", "", unit or "")
        exact: list[dict] = []
        fuzzy: list[dict] = []
        for row in rows:
            chapter = str(row.get("chapter", ""))
            node_type = str(row.get("node_type", ""))
            compact_chapter = re.sub(r"\s+", "", chapter)
            if not compact_unit:
                if (
                    node_type == "book_outline"
                    or row.get("knowledge_point") == "全书目录"
                ):
                    exact.append(row)
                continue
            if chapter == unit or row.get("unit") == unit:
                exact.append(row)
            elif compact_unit and compact_chapter and (
                compact_unit in compact_chapter
                or (compact_chapter in compact_unit and len(compact_chapter) >= 2)
            ):
                fuzzy.append(row)
        ranked_rows = [*exact, *fuzzy][:top_k]
        return [
            {
                "id": row.get("id"),
                "text": row.get("chunk_text", ""),
                "score": 1.0,
                "fusion_score": 1.0,
                "doc_id": row.get("doc_id", ""),
                "subject": row.get("subject", ""),
                "grade": row.get("grade", ""),
                "chapter": row.get("chapter", ""),
                "knowledge_point": row.get("knowledge_point", ""),
                "chunk_type": row.get("chunk_type", "outline"),
                "unit": row.get("unit", unit),
                "section_path": row.get("section_path", ""),
                "source_file": row.get("source_file", ""),
                "file_type": row.get("file_type", ""),
                "page": row.get("page", 0),
                **_extra_retrieval_fields(row),
                "_source": "outline",
            }
            for row in ranked_rows
        ]

    def _rrf_fusion(self, dense_results: list[dict], sparse_results: list[dict], top_k: int) -> list[dict]:
        """RRF（倒数排名融合）合并两路检索结果"""
        from collections import defaultdict

        k = settings.RRF_K
        score_map = defaultdict(float)
        doc_map: dict[int, dict] = {}

        for rank, doc in enumerate(dense_results):
            doc_id = int(doc["id"])
            score_map[doc_id] += 1.0 / (k + rank + 1)
            doc_map[doc_id] = dict(doc)

        for rank, doc in enumerate(sparse_results):
            doc_id = int(doc["id"])
            score_map[doc_id] += 1.0 / (k + rank + 1)
            current = doc_map.setdefault(doc_id, dict(doc))
            for key, value in doc.items():
                if key.endswith("_raw_score"):
                    current[key] = value

        scored_docs = [(score_map[doc_id], doc) for doc_id, doc in doc_map.items()]

        scored_docs.sort(key=lambda x: x[0], reverse=True)

        # 重新分配归一化得分
        max_score = scored_docs[0][0] if scored_docs else 1
        results = []
        for score, doc in scored_docs[:top_k]:
            result_doc = dict(doc)
            fusion_score = round(score / max_score, 4)
            result_doc["fusion_score"] = fusion_score
            result_doc["score"] = fusion_score
            results.append(result_doc)

        return results

    def delete_by_doc_id(self, doc_id: str):
        """根据 doc_id 删除所有相关切片"""
        collection_name = settings.MILVUS_COLLECTION
        logger.info(f"删除 doc_id={doc_id} 的切片")
        self.milvus_client.delete(
            collection_name=collection_name,
            filter=f"doc_id == '{doc_id}'",
        )
        # 兼容旧数据：早期切片的 doc_id 是随机 UUID，但 source_file 带文档记录 ID 前缀。
        legacy_rows = self.milvus_client.query(
            collection_name=collection_name,
            filter=f"source_file like '{doc_id}_%'",
            output_fields=["doc_id"],
            limit=10000,
        )
        legacy_ids = sorted(
            {row.get("doc_id") for row in legacy_rows if row.get("doc_id")}
        )
        if legacy_ids:
            values = ", ".join(f"'{item}'" for item in legacy_ids)
            self.milvus_client.delete(
                collection_name=collection_name,
                filter=f"doc_id in [{values}]",
            )
        self._rebuild_bm25_index()
        logger.info(f"删除完成")

    @property
    def collection_stats(self) -> dict:
        """获取集合统计信息"""
        collection_name = settings.MILVUS_COLLECTION
        try:
            rows = self.milvus_client.query(
                collection_name=collection_name,
                filter="",
                output_fields=["count(*)"],
            )
            if rows:
                return {"row_count": int(rows[0].get("count(*)", 0))}
        except Exception as e:
            logger.warning(f"查询 Milvus 集合行数失败，回退到集合统计信息: {e}")
        stats = self.milvus_client.get_collection_stats(collection_name)
        return {"row_count": stats.get("row_count", 0)}
