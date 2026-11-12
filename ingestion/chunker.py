"""文档切片模块。

输入是 LangChain Document 列表，输出是可直接传给 K12VectorStore 的统一
chunk 字典列表。不同策略负责决定切片边界：

- recursive: 按段落、句子逐步回退的递归字符切片；
- markdown: 按 Markdown 标题层级切片；
- semantic: 根据相邻文本的语义距离切片；
- textbook: 按教材章节、目录和标题结构切片。

注意：MinerU 结构化文件使用 ``ingestion.mineru.split_mineru_file``，
不在本模块中处理。
"""

import uuid
from typing import Any

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
)

# SemanticChunker 位于 langchain_experimental。该项目允许未安装该可选依赖，
# 此时 semantic 策略会在运行时自动降级为 recursive 策略。
try:
    from langchain_experimental.text_splitter import SemanticChunker

    _has_semantic = True
except ImportError:
    SemanticChunker = None
    _has_semantic = False
from langchain_core.documents import Document

from config import settings
from core.embeddings import get_embedding_model
from ingestion.textbook_chunker import split_textbook_documents
from utils.logger import logger


# splitter 属于无请求状态的共享对象，缓存在模块级避免每次切片都重新创建。
# semantic splitter 还会持有 Embedding 模型，初始化成本更高。
_recursive_splitter = None
_semantic_splitter = None


def _get_recursive_splitter() -> RecursiveCharacterTextSplitter:
    """懒加载递归字符切片器，并按配置应用 chunk 大小和重叠长度。"""
    global _recursive_splitter
    if _recursive_splitter is None:
        # separators 从大边界到小边界排列：优先段落，其次换行、句号、
        # 英文句点、空格，最后才按单个字符兜底。
        _recursive_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", ".", " ", ""],
            length_function=len,
        )
    return _recursive_splitter


def _get_semantic_splitter() -> SemanticChunker:
    """懒加载语义切片器，并复用向量检索使用的 BGE Embedding 模型。"""
    global _semantic_splitter
    if _semantic_splitter is None:
        # Embedding 模型本身也是单例，这里将其包装为 SemanticChunker。
        # percentile 表示根据语义距离分布的百分位自动寻找切分断点。
        embedding_model = get_embedding_model()
        _semantic_splitter = SemanticChunker(
            embedding=embedding_model,
            breakpoint_threshold_type="percentile",
        )
    return _semantic_splitter


def _enforce_max_chunk_size(chunks: list[Document]) -> list[Document]:
    """对超大 chunk 二次切分，解决长段落黑洞和语义距离漂移问题。

    长段落黑洞：相邻句子语义始终相似 → 整段无断点 → 变成巨大 chunk。
    语义漂移：句1~句50逐句相似，但首尾已完全不同 → 局部相似掩盖了全局漂移。
    两者都通过硬性大小上限 + 递归切分兜底来解决。
    """
    result = []
    splitter = _get_recursive_splitter()
    for chunk in chunks:
        # 语义切片只保证语义断点，不保证绝对长度；超过配置上限的块
        # 再交给递归切片器进行物理级二次拆分。
        if len(chunk.page_content) > settings.CHUNK_SIZE:
            result.extend(splitter.split_documents([chunk]))
        else:
            result.append(chunk)
    return result


def split_documents(
        docs: list[Document],
        subject: str = "",
        grade: str = "",
        chapter: str = "",
        strategy: str = "recursive",
        doc_id: str | None = None,
        outline: dict[int, str] | None = None,
) -> list[dict]:
    """
    将加载后的 Document 列表按策略切分为切片。

    参数:
        docs: 原始文档列表
        subject: 学科（如 数学）
        grade: 年级（如 七年级）
        chapter: 章节名称
        strategy: 切分策略（textbook / recursive / semantic / markdown）

    返回:
        切片字典列表，每项包含 text, doc_id, subject, grade, chapter 等字段

    策略说明：
        textbook: 调用教材专用切片器，可使用预先提取的目录 outline；
        markdown: 按 #、##、### 标题切分；
        semantic: 按语义断点切分，并对超长结果二次切分；
        recursive/其他值: 使用递归字符切片作为通用兜底策略。
    """
    logger.info(f"开始切片: strategy={strategy}, docs={len(docs)}个")

    # 根据 strategy 选择 Document 级别的切片实现。
    if strategy == "textbook":
        chunks = split_textbook_documents(docs, chapter=chapter, outline=outline)
    elif strategy == "markdown":
        chunks = _split_markdown(docs)
    elif strategy == "semantic":
        chunks = _split_semantic(docs)
    else:
        # 未知 strategy 也使用稳定的 recursive 策略，避免导入流程直接失败。
        chunks = _split_recursive(docs)

    # 统一封装为向量库需要的普通字典格式。
    # 如果上层未传 doc_id，则生成一个 UUID，保证本批 chunk 归属同一文档。
    doc_id = doc_id or str(uuid.uuid4())
    result = []
    for i, chunk in enumerate(chunks):
        # chunk_index 是切片在当前文档中的顺序；subject/grade 等业务字段
        # 由调用方传入，标题、页码和来源等字段优先复用 chunk.metadata。
        result.append({
            "text": chunk.page_content,
            "doc_id": doc_id,
            "subject": subject,
            "grade": grade,
            "chapter": chunk.metadata.get("chapter") or chapter,
            "knowledge_point": chunk.metadata.get("knowledge_point", ""),
            "chunk_type": chunk.metadata.get("chunk_type", "text"),
            "chunk_index": i,
            "page": chunk.metadata.get("page", 0),
            "source_file": chunk.metadata.get("source_file", ""),
            "file_type": chunk.metadata.get("file_type", ""),
        })

    logger.info(f"切片完成，共 {len(result)} 个切片")
    return result


def _split_markdown(docs: list[Document]) -> list[Document]:
    """Markdown 标题层级切分：适合有层级结构的文档，非 md 文档回退递归切分"""
    logger.info("使用 Markdown 标题层级切分")

    # header1/header2/header3 会写入切片 metadata，便于后续引用和按章节检索。
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "header1"),
            ("##", "header2"),
            ("###", "header3"),
        ]
    )
    recursive = _get_recursive_splitter()
    chunks = []
    for doc in docs:
        if doc.metadata.get("file_type") == "md":
            # split_text 接收纯文本并返回带标题 metadata 的 Document 列表。
            sub_chunks = md_splitter.split_text(doc.page_content)
        else:
            # 同一批次可能混入 PDF/TXT，非 Markdown 文档直接使用递归切片。
            sub_chunks = recursive.split_documents([doc])
        for chunk in sub_chunks:
            # Markdown 标题块仍可能过长，因此执行统一的大小上限保护。
            if len(chunk.page_content) > settings.CHUNK_SIZE:
                chunks.extend(recursive.split_documents([chunk]))
            else:
                chunks.append(chunk)
    return chunks


def _split_recursive(docs: list[Document]) -> list[Document]:
    """递归字符切分：适合普通文本和试题"""
    logger.info(f"使用递归字符切分: chunk_size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP}")
    # 直接利用 LangChain splitter 保留原 Document 的 metadata。
    return _get_recursive_splitter().split_documents(docs)


def _split_semantic(docs: list[Document]) -> list[Document]:
    """语义切分：适合教材正文、概念讲解

    会二次拆分超大 chunk，防止两个典型问题：
    1. 长段落黑洞 — 语义连贯的长段落找不到断点，整段变成一个 chunk
    2. 语义距离漂移 — 相邻句逐对相似但首尾已完全不同，局部相似掩盖全局漂移
    """
    if not _has_semantic:
        # semantic 依赖是可选安装项，缺失时不能让整个文档入库失败，
        # 因此降级到通用 recursive 策略。
        logger.warning("SemanticChunker 不可用，回退到递归切分")
        return _get_recursive_splitter().split_documents(docs)
    splitter = _get_semantic_splitter()
    # 第一轮按语义距离切分，第二轮把仍然过大的块按字符边界拆开。
    chunks = splitter.split_documents(docs)
    logger.debug(f"语义切分得到 {len(chunks)} 个一级切片")
    return _enforce_max_chunk_size(chunks)
