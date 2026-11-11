"""Structure-aware chunking for textbook pages.

The PDF loader returns one LangChain ``Document`` per PDF page.  This module
keeps that source-page boundary, recognises common textbook headings and
pedagogical sections, and avoids mixing concepts with exercises or notes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from utils.logger import logger


_CHAPTER_TITLES = {
    "小数乘法",
    "位置",
    "小数除法",
    "可能性",
    "简易方程",
    "多边形的面积",
    "数学广角—植树问题",
    "数学广角——植树问题",
    "数学广角-植树问题",
    "总复习",
}

_SECTION_TITLES = {
    "小数乘整数",
    "小数乘小数",
    "积的近似数",
    "整数乘法运算律推广到小数",
    "除数是整数的小数除法",
    "一个数除以小数",
    "商的近似数",
    "循环小数",
    "用计算器探索规律",
    "用数对表示位置",
    "用字母表示数",
    "方程的意义",
    "等式的性质",
    "解方程",
    "实际问题与方程",
    "平行四边形的面积",
    "三角形的面积",
    "梯形的面积",
    "组合图形的面积",
    "植树问题",
}

_NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?P<number>\d{1,2})\s*[.、]?\s*(?P<title>[\u4e00-\u9fffA-Za-z]{2,20})\s*$"
)
_PAGE_FOOTER_RE = re.compile(r"^\s*\d{1,3}\s*$")
_DEFINITION_RE = re.compile(
    r"(定义|叫作|叫做|称为|是方程|等式的性质|计算公式|面积公式|数量关系)"
)
_EXAMPLE_RE = re.compile(r"^\s*(?:例题?\s*\d+|例\s*\d+|例[一二三四五六七八九十]+)")
_NOTE_RE = re.compile(r"(你知道吗|生活中的数学|数学游戏|阅读与思考|背景知识|本单元结束了)")
_EXERCISE_RE = re.compile(
    r"^\s*(?:做一做|练习[一二三四五六七八九十百\d]+|整理和复习|"
    r"计算下面|解下列|下面哪些|看图列|看图计算|列方程|列式|判断下面|"
    r"填空|选择|解决问题|你能自己写)"
)
_INLINE_SECTION_RE = re.compile(
    r"(?=做一做|练习[一二三四五六七八九十百\d]+|整理和复习|数学游戏|"
    r"你知道吗|生活中的数学|本单元结束了)"
)
_TOC_LEADING_NUMBER_RE = re.compile(
    r"^\s*(?P<number>[1-9]\d?)[\s.、：:]*"
    r"(?P<title>[\u4e00-\u9fff][^\n]{1,30}?)\s*$"
)
_TOC_TRAILING_NUMBER_RE = re.compile(
    r"^\s*(?P<title>[\u4e00-\u9fff][^\n]{1,30}?)"
    r"\s*(?P<number>[1-9]\d?)\s*$"
)


@dataclass
class _PageBlock:
    body: list[str] = field(default_factory=list)
    kind: str = "text"
    page: int = 0
    chapter: str = ""
    section: str = ""

    def add(self, line: str) -> None:
        if line.strip():
            self.body.append(line.strip())

    @property
    def text(self) -> str:
        return "\n".join(self.body).strip()


def split_textbook_documents(
    docs: list[Document],
    *,
    chapter: str = "",
    outline: dict[int, str] | None = None,
    max_chars: int = settings.CHUNK_SIZE,
    overlap: int = settings.CHUNK_OVERLAP,
) -> list[Document]:
    """Split page-level textbook documents into structure-aware chunks."""
    if not docs:
        return []

    base_chapter = chapter.strip()
    current_chapter = base_chapter
    current_section = ""
    output: list[Document] = []

    for doc in docs:
        page = int(doc.metadata.get("page", 0) or 0)
        blocks: list[_PageBlock] = []
        current = _PageBlock(
            page=page,
            chapter=current_chapter,
            section=current_section,
        )

        def flush() -> None:
            nonlocal current
            if current.text:
                current.chapter = current_chapter
                current.section = current_section
                blocks.append(current)
            current = _PageBlock(
                page=page,
                chapter=current_chapter,
                section=current_section,
            )

        for raw_line in doc.page_content.splitlines():
            for segment in _split_inline_sections(raw_line):
                line = segment.strip()
                if not line or _PAGE_FOOTER_RE.fullmatch(line):
                    continue

                heading = _detect_heading(
                    line,
                    has_explicit_chapter=bool(base_chapter),
                    outline=outline,
                )
                if heading:
                    flush()
                    level, title, remainder = heading
                    if level == "chapter":
                        current_chapter = title
                        current_section = ""
                    else:
                        current_section = title
                    line = remainder
                    if not line:
                        continue

                line_kind = _line_kind(line)
                if line_kind in {"exercise", "note", "example"} and current.kind != line_kind:
                    flush()
                    current.kind = line_kind
                elif current.kind == "text" and line_kind == "concept":
                    current.kind = "concept"

                current.add(line)

        flush()
        output.extend(
            _materialize_blocks(
                blocks,
                source_metadata=doc.metadata,
                max_chars=max_chars,
                overlap=overlap,
            )
        )

    logger.info(
        "教材结构切片完成: pages=%d, chunks=%d",
        len(docs),
        len(output),
    )
    return output


def _detect_heading(
    line: str,
    *,
    has_explicit_chapter: bool,
    outline: dict[int, str] | None = None,
) -> tuple[str, str, str] | None:
    compact = re.sub(r"\s+", " ", line).strip()

    if outline and not has_explicit_chapter:
        for number, title in sorted(
            outline.items(),
            key=lambda item: len(item[1]),
            reverse=True,
        ):
            match = re.search(
                rf"({number})(?:\s*0)?\s*[：:.\-—]*\s*{re.escape(title)}",
                compact,
            )
            if match:
                return (
                    "chapter",
                    f"{number} {title}",
                    _heading_remainder(compact[match.end() :]),
                )

    for title in sorted(_CHAPTER_TITLES, key=len, reverse=True):
        match = re.search(
            rf"([1-8])(?:\s*0)?\s*[：:.\-—]*\s*{re.escape(title)}",
            compact,
        )
        if match and not has_explicit_chapter:
            return (
                "chapter",
                f"{match.group(1)} {title}",
                _heading_remainder(compact[match.end() :]),
            )

    match = _NUMBERED_HEADING_RE.match(line)
    if match:
        number = match.group("number")
        title = match.group("title").strip(" .、")
        if _looks_like_heading(title):
            full_title = f"{number} {title}"
            return "section", full_title, _heading_remainder(compact[match.end() :])

    for title in sorted(_SECTION_TITLES, key=len, reverse=True):
        position = compact.find(title)
        if position >= 0:
            remainder = compact[:position] + compact[position + len(title) :]
            return "section", title, _heading_remainder(remainder)
    return None


def _heading_remainder(text: str) -> str:
    remainder = text.strip(" \u3000:：.、")
    remainder = re.sub(r"^[0-9一二三四五六七八九十]{1,3}\s*", "", remainder)
    return remainder if not _is_page_noise(remainder) else ""


def _split_inline_sections(line: str) -> list[str]:
    return [part for part in _INLINE_SECTION_RE.split(line) if part.strip()]


def extract_textbook_outline(docs: list[Document]) -> dict[int, str]:
    """Extract numbered chapter titles from a textbook's table of contents."""
    toc_start = next(
        (
            index
            for index, doc in enumerate(docs)
            if re.search(r"目\s*录", doc.page_content)
        ),
        None,
    )
    if toc_start is None:
        return {}

    outline: dict[int, str] = {}
    for doc in docs[toc_start : toc_start + 3]:
        for raw_line in doc.page_content.splitlines():
            line = re.sub(r"[\u3000\t]+", " ", raw_line).strip()
            if not line or _PAGE_FOOTER_RE.fullmatch(line):
                continue
            if re.fullmatch(r"目\s*录", line):
                continue

            match = _TOC_LEADING_NUMBER_RE.match(line)
            if not match:
                match = _TOC_TRAILING_NUMBER_RE.match(line)
            if not match:
                continue

            number = int(match.group("number"))
            title = re.sub(r"\s+", "", match.group("title")).strip(" .、:：")
            if (
                not _looks_like_heading(title)
                or len(title) < 2
                or title.startswith(("第", "本", "教材", "目录"))
            ):
                continue
            outline.setdefault(number, title)

    if outline:
        logger.info(
            "从教材目录提取章节: %s",
            ", ".join(f"{number} {title}" for number, title in sorted(outline.items())),
        )
    return outline


def _looks_like_heading(title: str) -> bool:
    if len(title) < 2 or len(title) > 24:
        return False
    if re.search(r"[=<>×÷+\-/()（）%？?！!，。；;]", title):
        return False
    return any("\u4e00" <= char <= "\u9fff" for char in title)


def _line_kind(line: str) -> str:
    if _NOTE_RE.search(line):
        return "note"
    if _EXERCISE_RE.search(line):
        return "exercise"
    if _EXAMPLE_RE.search(line):
        return "example"
    if _DEFINITION_RE.search(line):
        return "concept"
    return "text"


def _materialize_blocks(
    blocks: list[_PageBlock],
    *,
    source_metadata: dict,
    max_chars: int,
    overlap: int,
) -> list[Document]:
    result: list[Document] = []
    for block in blocks:
        body = block.text
        if not body or _is_page_noise(body):
            continue

        header = _build_context_header(block)
        separator = "\n" if header else ""
        available = max(80, max_chars - len(header) - len(separator))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available,
            chunk_overlap=min(overlap, max(0, available // 4)),
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
            length_function=len,
        )
        parts = [body] if len(body) <= available else splitter.split_text(body)
        for part in parts:
            part = part.strip()
            if not part or _is_page_noise(part):
                continue
            text = f"{header}{separator}{part}" if header else part
            metadata = {
                **source_metadata,
                "chapter": block.chapter,
                "knowledge_point": block.section or block.chapter,
                "chunk_type": block.kind,
                "page": block.page,
            }
            result.append(Document(page_content=text, metadata=metadata))
    return result


def _build_context_header(block: _PageBlock) -> str:
    labels = []
    if block.chapter:
        labels.append(block.chapter)
    if block.section and block.section != block.chapter:
        labels.append(block.section)
    if block.kind != "text":
        labels.append(
            {
                "concept": "概念",
                "example": "例题",
                "exercise": "练习",
                "note": "拓展阅读",
            }.get(block.kind, block.kind)
        )
    return f"【{'｜'.join(labels)}】" if labels else ""


def _is_page_noise(text: str) -> bool:
    compact = re.sub(r"\s+", "", text)
    if not compact:
        return True
    return bool(re.fullmatch(r"\d{1,5}", compact))
