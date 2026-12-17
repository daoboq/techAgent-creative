"""MinerU structured-output ingestion and heading-aware chunking."""

from __future__ import annotations

import json
import re
import uuid
import hashlib
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import settings
from utils.logger import logger


_PAGE_MARKER_RE = re.compile(
    r"<!--\s*(?:page|page_idx)\s*[:=]?\s*(\d+)\s*-->",
    re.IGNORECASE,
)
_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_PAGE_NOISE_RE = re.compile(r"^\s*\d{1,5}\s*$")
_HEADING_TYPES = {"title", "heading", "doc_title", "paragraph_title"}
_TEXT_TYPES = {"text", "paragraph", "list", "code"}
_STRUCTURAL_TYPES = {"table", "equation", "formula", "image", "figure", "chart"}
_FURNITURE_TYPES = {"header", "footer", "page_number", "page_header", "page_footer"}
_STEM_SUBJECTS = {"数学", "物理", "化学", "生物"}
_UNIT_HEADING_RE = re.compile(
    r"^(?P<unit>第[一二三四五六七八九十百零〇0-9]+单元|Unit\s*\d+)(?:\s+|$)"
)
_ARTICLE_LINE_RE = re.compile(
    r"^\s*(?P<number>\d{1,2})\s*\*?\s*(?P<title>.+?)\s*/\s*"
    r"(?P<author>.+?)\s+(?P<page>\d{1,3})\s*$"
)
_CONTINUATION_LINE_RE = re.compile(
    r"^\s*(?P<title>——.+?)\s*/\s*(?P<author>.+?)\s+(?P<page>\d{1,3})\s*$"
)
_ARTICLE_TITLE_ONLY_RE = re.compile(
    r"^\s*(?P<number>\d{1,2})\s*\*?\s*(?P<title>[^/]+?)\s*$"
)
_STEM_CHAPTER_RE = re.compile(
    r"^(?:(?P<cn>第[一二三四五六七八九十百零〇0-9]+(?:章|单元))\s*"
    r"(?P<cn_title>.*?)|(?P<number>\d{1,2})\s+(?P<num_title>.+?))"
    r"(?:\s+(?P<page>\d{1,3}))?$"
)
_STEM_SECTION_RE = re.compile(
    r"^(?:(?P<cn>第[一二三四五六七八九十百零〇0-9]+节)\s*(?P<cn_title>.*?)"
    r"|(?P<number>\d{1,2}\.\d{1,2})\s*(?P<num_title>.+?))"
    r"(?:\s+(?P<page>\d{1,3}))?$"
)
_ACTIVITY_TITLE_RE = re.compile(
    r"^(?:做一做|练习[一二三四五六七八九十百零〇0-9]+|实验(?:[:：].*)?|"
    r"探究(?:[:：].*)?|活动(?:[:：].*)?|阅读资料|整理和复习|总复习)$"
)
_EXPERIMENT_TITLE_RE = re.compile(r"^(?:实验|探究|活动)(?:[:：].*)?$")
_EXERCISE_TITLE_RE = re.compile(
    r"^(?:做一做|练习[一二三四五六七八九十百零〇0-9]+|习题|作业|复习题|测试|"
    r"整理和复习)$"
)
_EXERCISE_HEADING_RE = re.compile(
    r"^[①②③④⑤⑥⑦⑧⑨⑩0-9]+\s*[.、]?\s*"
    r"(?:计算|填表|填空|解下列方程|解方程|判断|选择|看图|列方程|解决问题|"
    r"根据|把|先|下面|一|二)"
)
_CIRCLED_EXERCISE_RE = re.compile(r"^[①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳]")
_AUXILIARY_BOOK_ENTRY_RE = re.compile(r"(?:掷一掷|综合与实践|数学游戏|数学活动)")
_RULE_TEXT_RE = re.compile(
    r"(?:定义|法则|规律|公式|定理|性质|原理|定律|计算方法|叫做|叫作|称为|"
    r"先按照|先按|再点|再确定|再除|适用于|等于.+(?:所以|因此))"
)
_EXAMPLE_TEXT_RE = re.compile(
    r"(?:^\s*(?:例\s*\d+|例题|问题\s*\d+)|买\d+|需要多少钱|一共需要多少|"
    r"求.+(?:是多少|多少|面积|体积|速度))"
)
_UNRESOLVED_REFERENCE_RE = re.compile(r"(?:如图|见(?:上|下)图|上题|如下图|如下图所示)")
_OUTLINE_NOISE_HEADING_RE = re.compile(
    r"^(?:阅读与理解|分析与解答|回顾与反思|计价标准|成长小档案|学习表现|"
    r"后记|识字表|你知道吗[？?]?|本单元结束了.*|收费标准|计算)$"
)
_FOOTNOTE_MARK_RE = re.compile(r"(?:\$\^\{?[①-⑳]\}?\$|\^\{?[①-⑳]\}?|[①-⑳])")
_PEDAGOGICAL_TITLES = {
    "写作",
    "写作实践",
    "口语交际",
    "综合性学习",
    "名著导读",
    "读读写写",
    "思考探究",
    "积累拓展",
    "预习",
    "阅读提示",
    "课外古诗词诵读",
}
_STANDALONE_SECTION_TITLES = {
    "写作",
    "写作实践",
    "口语交际",
    "综合性学习",
    "名著导读",
    "课外古诗词诵读",
}


@dataclass
class _MineruBlock:
    block_type: str
    text: str
    page: int
    level: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _OutlineArticle:
    number: str
    title: str
    author: str
    page: int = 0

    @property
    def display_title(self) -> str:
        return f"{self.number} {self.title}"


@dataclass
class _UnitOutline:
    title: str
    page: int
    articles: list[_OutlineArticle] = field(default_factory=list)
    other_entries: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        lines = [f"【{self.title}｜单元目录】", "阅读课文："]
        for article in self.articles:
            suffix = f" / {article.author}" if article.author else ""
            lines.append(f"{article.display_title}{suffix}")
        if self.other_entries:
            lines.extend(["", "其他板块：", *self.other_entries])
        return "\n".join(lines).strip()


@dataclass
class _StemChapter:
    title: str
    page: int = 0
    sections: list[str] = field(default_factory=list)


@dataclass
class _StemOutline:
    chapters: list[_StemChapter] = field(default_factory=list)
    page: int = 0
    pages: set[int] = field(default_factory=set)


@dataclass
class _PendingChunk:
    texts: list[str] = field(default_factory=list)
    block_type: str = "text"
    page: int = 0
    unit: str = ""
    chapter: str = ""
    section: str = ""
    heading_path: list[str] = field(default_factory=list)
    bundle_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(item for item in self.texts if item).strip()


def split_mineru_file(
    file_path: str,
    *,
    subject: str = "",
    grade: str = "",
    chapter: str = "",
    max_chars: int = settings.CHUNK_SIZE,
    overlap: int = settings.CHUNK_OVERLAP,
    doc_id: str | None = None,
    source_file: str | None = None,
    source_type: str | None = None,
) -> list[dict]:
    """Read MinerU content_list JSON or Markdown and build structured chunks."""
    path = Path(file_path)
    blocks = _load_blocks(path)
    if not blocks:
        raise ValueError(
            "MinerU 文件未解析出有效 block；JSON 需为 content_list 数组，"
            "Markdown 需包含 # 标题或 page 标记"
        )

    textbook_profile = "stem" if subject.strip() in _STEM_SUBJECTS else "language"
    outlines, outline_pages = _extract_unit_outlines(blocks)
    stem_outline = _extract_stem_outline(blocks) if textbook_profile == "stem" else _StemOutline()
    if stem_outline.chapters:
        outline_pages = set(outline_pages) | set(stem_outline.pages)
    chunks = _split_blocks(
        blocks,
        source_file=source_file or path.name,
        file_type=source_type or path.suffix.lstrip(".").lower(),
        subject=subject,
        grade=grade,
        base_chapter=chapter.strip(),
        max_chars=max_chars,
        overlap=overlap,
        doc_id=doc_id or str(uuid.uuid4()),
        outlines=outlines,
        outline_pages=outline_pages,
        stem_outline=stem_outline,
        textbook_profile=textbook_profile,
    )
    logger.info(
        "MinerU 结构化切片完成: file=%s, blocks=%d, chunks=%d",
        path.name,
        len(blocks),
        len(chunks),
    )
    return chunks


def _load_blocks(path: Path) -> list[_MineruBlock]:
    text = path.read_text(encoding="utf-8-sig").strip()
    if path.suffix.lower() == ".json":
        return _load_json_blocks(text)
    if path.suffix.lower() == ".md":
        return _load_markdown_blocks(text)
    raise ValueError("MinerU 结构化入库仅支持 content_list.json 或 Markdown")


def _load_json_blocks(raw: str) -> list[_MineruBlock]:
    data = json.loads(raw)
    items = _find_content_list(data)
    blocks: list[_MineruBlock] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        block_type = _normalize_block_type(item)
        page = _block_page(item)
        text = _extract_block_text(item, block_type)
        if not text:
            continue
        if block_type in {"image", "figure", "chart"}:
            caption_text = re.sub(
                r"\[(?:图片|图表):[^\]]*\]",
                "",
                text,
            ).strip()
            if not caption_text:
                continue
        if (
            block_type == "furniture"
            and str(item.get("type", "")).lower() in {"header", "page_header"}
            and text.strip() in _PEDAGOGICAL_TITLES
        ):
            block_type = "heading"
        level = _block_level(item)
        metadata = {
            key: value
            for key, value in item.items()
            if key in {
                "img_path",
                "bbox",
                "table_body",
                "text_format",
                "raw_type",
                "continues_prev",
                "continues_next",
            }
        }
        metadata["raw_type"] = str(item.get("type", "text")).lower()
        metadata["raw_content"] = str(
            item.get("table_body")
            or item.get("raw_content")
            or text
        )
        blocks.append(
            _MineruBlock(
                block_type=block_type,
                text=text,
                page=page,
                level=level,
                metadata=metadata,
            )
        )
    return blocks


def _find_content_list(data: Any) -> list[dict]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict):
        return []

    for key in ("content_list", "blocks", "items"):
        value = data.get(key)
        if isinstance(value, list):
            return value

    pdf_info = data.get("pdf_info")
    if isinstance(pdf_info, list):
        items = []
        for page_index, page in enumerate(pdf_info):
            if not isinstance(page, dict):
                continue
            for block in page.get("para_blocks", page.get("blocks", [])):
                if isinstance(block, dict):
                    item = dict(block)
                    item.setdefault("page_idx", page_index)
                    items.append(item)
        return items

    pages = data.get("pages")
    if isinstance(pages, list):
        items = []
        for page_index, page in enumerate(pages):
            if not isinstance(page, dict):
                continue
            for block in page.get("blocks", page.get("para_blocks", [])):
                if isinstance(block, dict):
                    item = dict(block)
                    item.setdefault("page_idx", page_index)
                    items.append(item)
        return items
    return []


def _load_markdown_blocks(raw: str) -> list[_MineruBlock]:
    blocks: list[_MineruBlock] = []
    page = 1
    paragraph: list[str] = []

    def flush_paragraph() -> None:
        if paragraph:
            text = "\n".join(paragraph).strip()
            if text:
                blocks.append(_MineruBlock("text", text, page))
            paragraph.clear()

    for raw_line in raw.splitlines():
        page_match = _PAGE_MARKER_RE.search(raw_line)
        if page_match:
            flush_paragraph()
            page = int(page_match.group(1)) + 1
            continue

        heading = _MARKDOWN_HEADING_RE.match(raw_line.strip())
        if heading:
            flush_paragraph()
            blocks.append(
                _MineruBlock(
                    "heading",
                    heading.group(2).strip(),
                    page,
                    level=len(heading.group(1)),
                    metadata={"raw_type": "markdown_heading"},
                )
            )
            continue

        if raw_line.strip():
            paragraph.append(raw_line.rstrip())
        else:
            flush_paragraph()
    flush_paragraph()
    return blocks


def _normalize_block_type(item: dict) -> str:
    raw_type = str(item.get("type", "text")).lower()
    if raw_type in _FURNITURE_TYPES:
        return "furniture"
    if raw_type == "index":
        return "index"
    if raw_type in _HEADING_TYPES:
        return "heading"
    if raw_type in {"interline_equation", "inline_equation"}:
        return "equation"
    if raw_type in _STRUCTURAL_TYPES:
        return raw_type
    if raw_type in _TEXT_TYPES:
        return raw_type
    return "text"


def _block_page(item: dict) -> int:
    if item.get("page_idx") is not None:
        try:
            return int(item["page_idx"]) + 1
        except (TypeError, ValueError):
            pass
    try:
        return max(1, int(item.get("page", 1)))
    except (TypeError, ValueError):
        return 1


def _block_level(item: dict) -> int:
    for key in ("text_level", "level", "heading_level"):
        value = item.get(key)
        if value is not None:
            try:
                return max(1, int(value))
            except (TypeError, ValueError):
                pass
    return 1 if _normalize_block_type(item) == "heading" else 0


def _extract_unit_outlines(
    blocks: list[_MineruBlock],
) -> tuple[list[_UnitOutline], set[int]]:
    """Parse TOC pages into one canonical outline per unit."""
    toc_start = next(
        (index for index, block in enumerate(blocks) if "目录" in block.text),
        None,
    )
    if toc_start is None:
        return [], set()

    outlines_by_title: dict[str, _UnitOutline] = {}
    current: _UnitOutline | None = None
    toc_pages: set[int] = set()
    seen_outline_content = False

    for block in blocks[toc_start:]:
        if block.block_type == "heading" and seen_outline_content:
            break
        if block.block_type == "heading":
            continue

        for raw_line in block.text.splitlines():
            line = re.sub(r"^\s*(?:[-•·]|\d+[.、])\s*", "", raw_line).strip()
            if not line or re.fullmatch(r"目\s*录(?:\s*[IVXLC]+)?", line):
                continue

            unit_match = _UNIT_HEADING_RE.match(line)
            if unit_match:
                unit_title = _normalize_heading_text(unit_match.group("unit"))
                current = outlines_by_title.setdefault(
                    unit_title,
                    _UnitOutline(title=unit_title, page=block.page),
                )
                toc_pages.add(block.page)
                seen_outline_content = True
                remainder = line[unit_match.end() :].strip()
                if remainder.startswith("阅读"):
                    remainder = remainder[2:].strip()
                if remainder:
                    _consume_outline_line(current, remainder, block.page)
                continue

            if current is None:
                continue

            toc_pages.add(block.page)
            _consume_outline_line(current, line, block.page)

    return [
        item
        for item in outlines_by_title.values()
        if any(article.author for article in item.articles)
    ], toc_pages


def _consume_outline_line(outline: _UnitOutline, line: str, page: int) -> None:
    if not line or re.fullmatch(r"[IVXLC]+|\d{1,4}", line):
        return
    continuation = _CONTINUATION_LINE_RE.match(line)
    if continuation and outline.articles:
        article = outline.articles[-1]
        article.title += _normalize_heading_text(continuation.group("title"))
        article.author = _normalize_heading_text(continuation.group("author"))
        article.page = int(continuation.group("page"))
        return
    article = _ARTICLE_LINE_RE.match(line)
    if article:
        outline.articles.append(
            _OutlineArticle(
                number=article.group("number"),
                title=_normalize_heading_text(article.group("title")),
                author=_normalize_heading_text(article.group("author")),
                page=int(article.group("page")),
            )
        )
        return
    title_only = _ARTICLE_TITLE_ONLY_RE.match(line)
    if title_only:
        raw_title = _normalize_heading_text(title_only.group("title"))
        page_match = re.search(r"\s+(\d{1,3})$", raw_title)
        page_number = int(page_match.group(1)) if page_match else 0
        if page_match:
            raw_title = raw_title[: page_match.start()].strip()
        outline.articles.append(
            _OutlineArticle(
                number=title_only.group("number"),
                title=raw_title,
                author="",
                page=page_number,
            )
        )
        return
    cleaned = re.sub(r"\s*\d{1,3}\s*$", "", line).strip()
    if cleaned and cleaned not in {"目录", "阅读"}:
        outline.other_entries.append(cleaned)


def _normalize_heading_text(text: str) -> str:
    value = _FOOTNOTE_MARK_RE.sub("", str(text or ""))
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _extract_stem_outline(blocks: list[_MineruBlock]) -> _StemOutline:
    toc_start = next(
        (
            index
            for index, block in enumerate(blocks)
            if "目录" in _normalize_heading_text(block.text)
        ),
        None,
    )
    if toc_start is None:
        return _StemOutline()

    outline = _StemOutline(page=blocks[toc_start].page)
    seen_content = False
    toc_end = len(blocks)
    for index in range(toc_start + 1, len(blocks)):
        block = blocks[index]
        if block.block_type == "heading" and seen_content:
            toc_end = index
            break
        if block.block_type in {"furniture", "heading"}:
            continue
        if block.block_type not in {"index", "text"}:
            continue

        for raw_line in block.text.splitlines():
            indent = len(raw_line) - len(raw_line.lstrip(" "))
            line = re.sub(r"^\s*(?:[-•·])\s*", "", raw_line).strip()
            if not line or re.fullmatch(r"目\s*录", line):
                continue
            chapter_match = (
                None if indent >= 2 else _STEM_CHAPTER_RE.match(line)
            )
            if chapter_match:
                cn_title = chapter_match.group("cn")
                if cn_title:
                    title = f"{cn_title} {chapter_match.group('cn_title') or ''}".strip()
                else:
                    title = (
                        f"{chapter_match.group('number')} "
                        f"{chapter_match.group('num_title') or ''}"
                    ).strip()
                page_value = int(chapter_match.group("page") or 0)
                if not title or title in {"目录"}:
                    continue
                if _AUXILIARY_BOOK_ENTRY_RE.search(title):
                    seen_content = True
                    continue
                outline.chapters.append(_StemChapter(title=title, page=page_value))
                outline.pages.add(block.page)
                seen_content = True
                continue

            section_match = _STEM_SECTION_RE.match(line)
            if section_match and outline.chapters:
                number = section_match.group("number")
                title = (
                    f"{section_match.group('cn')} "
                    f"{section_match.group('cn_title') or ''}".strip()
                    if section_match.group("cn")
                    else f"{number} {section_match.group('num_title') or ''}".strip()
                )
                if title and title not in outline.chapters[-1].sections:
                    outline.chapters[-1].sections.append(title)
                    outline.pages.add(block.page)
                seen_content = True
            elif indent >= 2 and outline.chapters and line not in {
                "阅读",
                "目录",
            }:
                cleaned = re.sub(r"\s+\d{1,3}\s*$", "", line).strip()
                if cleaned and cleaned not in outline.chapters[-1].sections:
                    outline.chapters[-1].sections.append(cleaned)
                    outline.pages.add(block.page)
                    seen_content = True

    current_chapter: _StemChapter | None = None
    for block_index in range(toc_end, len(blocks)):
        block = blocks[block_index]
        if block.block_type != "heading" or block.page in outline.pages:
            continue
        title = _normalize_heading_text(block.text)
        if not title or title == "#":
            continue
        matched = _match_stem_chapter(title, outline)
        if matched and re.fullmatch(r"\d{1,2}", title):
            if not _next_heading_completes_chapter(blocks, block_index, matched):
                matched = None
        if matched:
            current_chapter = matched
            if not matched.page:
                matched.page = block.page
            continue
        if not current_chapter:
            continue
        if _is_activity_title(title) or title in _PEDAGOGICAL_TITLES:
            continue
        if _OUTLINE_NOISE_HEADING_RE.match(title) or re.search(
            r"(?:\\|=|<|>)",
            title,
        ):
            continue
        if _heading_is_chapter_suffix(title, current_chapter.title):
            continue
        if title not in current_chapter.sections:
            current_chapter.sections.append(title)
    return outline


def _compact_heading(text: str) -> str:
    return re.sub(r"[\s：:，,。.、“”\"'（）()]+", "", str(text or ""))


def _match_stem_chapter(
    title: str,
    stem_outline: _StemOutline,
) -> _StemChapter | None:
    compact = _compact_heading(_normalize_heading_text(title))
    for chapter in stem_outline.chapters:
        chapter_compact = _compact_heading(chapter.title)
        if compact == chapter_compact:
            return chapter
        number_match = re.match(r"^(\d{1,2})(?:\s|$)", chapter.title)
        if number_match and compact == number_match.group(1):
            return chapter
    return None


def _heading_is_chapter_suffix(title: str, chapter_title: str) -> bool:
    compact_title = _compact_heading(title)
    compact_chapter = _compact_heading(chapter_title)
    number_stripped = re.sub(
        r"^(?:第[一二三四五六七八九十百零〇0-9]+(?:章|单元)|\d{1,2})",
        "",
        compact_chapter,
    )
    return bool(number_stripped and compact_title == number_stripped)


def _next_heading_completes_chapter(
    blocks: list[_MineruBlock],
    block_index: int,
    chapter: _StemChapter,
) -> bool:
    for block in blocks[block_index + 1 : block_index + 5]:
        if block.block_type != "heading":
            continue
        return _heading_is_chapter_suffix(
            _normalize_heading_text(block.text),
            chapter.title,
        )
    return False


def _is_activity_title(title: str) -> bool:
    normalized = _normalize_heading_text(title).strip()
    return bool(
        _ACTIVITY_TITLE_RE.match(normalized)
        or _EXPERIMENT_TITLE_RE.match(normalized)
        or _EXERCISE_TITLE_RE.match(normalized)
        or _EXERCISE_HEADING_RE.match(normalized)
        or _CIRCLED_EXERCISE_RE.match(normalized)
    )


def _detect_frontmatter_pages(blocks: list[_MineruBlock]) -> set[int]:
    toc_page = next(
        (block.page for block in blocks if "目录" in _normalize_heading_text(block.text)),
        None,
    )
    if toc_page is None:
        return set()
    frontmatter_terms = (
        "版权所有",
        "责任编辑",
        "ISBN",
        "人民教育出版社",
        "印次",
        "开本",
        "定价",
        "出版",
    )
    pages: set[int] = set()
    for page in sorted({block.page for block in blocks if block.page < toc_page}):
        page_text = "\n".join(block.text for block in blocks if block.page == page)
        hits = sum(term in page_text for term in frontmatter_terms)
        cover_markers = ("义务教育教科书", "教育部审定", "定价", "版权所有")
        if hits >= 2 or any(term in page_text for term in cover_markers) or any(
            _compact_heading(block.text) in {"编者的话", "前言", "说明"}
            for block in blocks
            if block.page == page and block.block_type == "heading"
        ):
            pages.add(page)
    return pages


def _match_outline_article(
    line: str,
    outlines: list[_UnitOutline],
) -> tuple[_UnitOutline, _OutlineArticle, str] | None:
    normalized = _normalize_heading_text(line)
    match = re.match(r"^\s*(?P<number>\d{1,2})\s*\*?\s*(?P<title>.+?)\s*$", normalized)
    if not match:
        return None
    number = match.group("number")
    title = match.group("title").strip()
    compact_title = re.sub(r"[\s，,。.：:]+", "", title)
    for outline in outlines:
        for article in outline.articles:
            if article.number != number:
                continue
            candidate = re.sub(r"[\s，,。.：:]+", "", article.title)
            if compact_title == candidate or candidate.startswith(compact_title):
                return outline, article, f"{article.number} {article.title}"
    return None


def _extract_block_text(item: dict, block_type: str) -> str:
    if block_type == "table":
        table = item.get("table_body") or item.get("text") or item.get("content") or ""
        caption = _join_values(
            item.get("table_caption")
            or item.get("caption")
            or item.get("table_footnote")
        )
        table_text = _html_to_text(_content_to_text(table))
        return "\n".join(part for part in (caption, table_text) if part).strip()

    if block_type in {"image", "figure", "chart"}:
        caption = _join_values(
            item.get("image_caption")
            or item.get("caption")
            or item.get("chart_caption")
            or item.get("text")
        )
        nested_content = _content_to_text(item.get("content")).strip()
        image_path = str(
            item.get("img_path")
            or item.get("image_path")
            or item.get("asset_path")
            or _find_nested_image_path(item.get("content"))
            or ""
        ).strip()
        description = "\n".join(
            part for part in (caption, nested_content) if part
        )
        if description and image_path:
            return f"{description}\n[图片: {image_path}]"
        return description or (f"[图片: {image_path}]" if image_path else "")

    text = item.get("text") or item.get("content") or ""
    if not text and isinstance(item.get("list_items"), list):
        text = "\n".join(
            str(entry.get("text", entry)) if isinstance(entry, dict) else str(entry)
            for entry in item["list_items"]
        )
    text = _content_to_text(text).strip()
    if block_type == "equation" and text and not text.startswith("$"):
        return f"公式：{text}"
    return text


def _join_values(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(
            text
            for item in value
            if (text := _content_to_text(item).strip())
        )
    return _content_to_text(value).strip() if value else ""


def _content_to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                nested = (
                    item.get("text")
                    or item.get("content")
                    or item.get("value")
                    or ""
                )
                nested_text = _content_to_text(nested)
                if nested_text:
                    parts.append(nested_text)
        return "\n".join(parts)
    if isinstance(value, dict):
        return _content_to_text(
            value.get("text") or value.get("content") or value.get("value") or ""
        )
    return str(value) if value is not None else ""


def _find_nested_image_path(value: Any) -> str:
    if isinstance(value, dict):
        for key in ("img_path", "image_path", "asset_path"):
            path = value.get(key)
            if path:
                return str(path)
        for nested in value.values():
            path = _find_nested_image_path(nested)
            if path:
                return path
    elif isinstance(value, list):
        for item in value:
            path = _find_nested_image_path(item)
            if path:
                return path
    return ""


def _split_blocks(
    blocks: list[_MineruBlock],
    *,
    source_file: str,
    file_type: str,
    subject: str,
    grade: str,
    base_chapter: str,
    max_chars: int,
    overlap: int,
    doc_id: str,
    outlines: list[_UnitOutline] | None = None,
    outline_pages: set[int] | None = None,
    stem_outline: _StemOutline | None = None,
    textbook_profile: str = "language",
) -> list[dict]:
    outlines = outlines or []
    outline_pages = outline_pages or set()
    stem_outline = stem_outline or _StemOutline()
    chunks: list[dict] = (
        _build_stem_outline_chunks(
            stem_outline,
            source_file=source_file,
            file_type=file_type,
            subject=subject,
            grade=grade,
            doc_id=doc_id,
            base_chapter=base_chapter,
        )
        if stem_outline.chapters
        else _build_outline_chunks(
            outlines,
            source_file=source_file,
            file_type=file_type,
            subject=subject,
            grade=grade,
            doc_id=doc_id,
            textbook_profile=textbook_profile,
        )
    )
    frontmatter_pages = _detect_frontmatter_pages(blocks)
    current_unit = ""
    current_chapter = base_chapter
    current_section = ""
    heading_path: list[str] = [base_chapter] if base_chapter else []
    last_heading_kind = ""
    bundle_seq = 0

    def bundle_id() -> str:
        return f"{doc_id}:b{bundle_seq}"

    pending = _PendingChunk(
        unit=current_unit,
        chapter=current_chapter,
        section=current_section,
        heading_path=list(heading_path),
        bundle_id=bundle_id(),
    )
    seen_on_page: set[tuple] = set()

    def flush() -> None:
        nonlocal pending
        text = pending.text
        if text:
            chunks.extend(
                _materialize_chunk(
                    pending,
                    source_file=source_file,
                    file_type=file_type,
                    subject=subject,
                    grade=grade,
                    max_chars=max_chars,
                    overlap=overlap,
                    doc_id=doc_id,
                    textbook_profile=textbook_profile,
                )
            )
        pending = _PendingChunk(
            unit=current_unit,
            chapter=current_chapter,
            section=current_section,
            heading_path=list(heading_path),
            bundle_id=bundle_id(),
        )

    for block_index, block in enumerate(blocks):
        if (
            block.block_type in {"furniture", "index"}
            or block.page in outline_pages
            or block.page in frontmatter_pages
        ):
            continue
        text = re.sub(r"\x00", "", block.text).strip()
        if not text or (
            block.block_type != "heading"
            and _PAGE_NOISE_RE.fullmatch(text)
        ):
            continue
        fingerprint = (
            block.page,
            block.block_type,
            re.sub(r"\s+", "", text),
            repr(block.metadata.get("bbox", "")),
        )
        if fingerprint in seen_on_page:
            continue
        seen_on_page.add(fingerprint)

        if block.block_type == "heading" or (
            block.block_type in _TEXT_TYPES and block.level > 0
        ):
            flush()
            level = block.level or 1
            title = _normalize_heading_text(text)
            if not title or title == "#":
                continue
            skip_heading = False
            if textbook_profile == "stem" and stem_outline.chapters:
                chapter_match = _match_stem_chapter(title, stem_outline)
                if chapter_match and re.fullmatch(r"\d{1,2}", title):
                    if not _next_heading_completes_chapter(
                        blocks,
                        block_index,
                        chapter_match,
                    ):
                        chapter_match = None
                if chapter_match:
                    current_chapter = chapter_match.title
                    current_section = ""
                    heading_path = [current_chapter]
                    last_heading_kind = "chapter"
                elif current_chapter and _heading_is_chapter_suffix(
                    title,
                    current_chapter,
                ):
                    # OCR may place the chapter number and chapter title in
                    # separate heading blocks.
                    skip_heading = True
                elif _is_activity_title(title):
                    current_section = title
                    heading_path = [
                        item
                        for item in (current_chapter, title)
                        if item
                    ]
                    last_heading_kind = "section"
                elif current_chapter:
                    current_section = title
                    heading_path = [
                        item
                        for item in (current_chapter, title)
                        if item
                    ]
                    last_heading_kind = "section"
                else:
                    skip_heading = True
            else:
                unit_match = _UNIT_HEADING_RE.fullmatch(title)
                article_match = _match_outline_article(title, outlines)
                if unit_match:
                    current_unit = _normalize_heading_text(unit_match.group("unit"))
                    current_chapter = current_unit
                    current_section = "单元导语"
                    heading_path = [current_unit]
                    last_heading_kind = "unit"
                elif article_match:
                    outline, _article, canonical_title = article_match
                    current_unit = outline.title
                    current_chapter = canonical_title
                    current_section = ""
                    heading_path = [outline.title, canonical_title]
                    last_heading_kind = "article"
                elif last_heading_kind == "article" and level <= 1:
                    # MinerU emits the author as a second level-1 doc_title.
                    skip_heading = True
                elif title in _STANDALONE_SECTION_TITLES:
                    current_chapter = title
                    current_section = ""
                    heading_path = [item for item in (current_unit, title) if item]
                    last_heading_kind = "section"
                elif (
                    title in _PEDAGOGICAL_TITLES
                    or (outlines and current_unit and level <= 1)
                ):
                    current_section = title
                    prefix = [current_unit] if current_unit else []
                    if current_chapter and current_chapter not in {current_unit, title}:
                        prefix.append(current_chapter)
                    heading_path = [*prefix, title]
                    last_heading_kind = "section"
                elif level <= 1 and not base_chapter:
                    current_chapter = title
                    current_section = ""
                    heading_path = [title]
                    last_heading_kind = "chapter"
                else:
                    current_section = title
                    prefix = []
                    if current_unit:
                        prefix.append(current_unit)
                    if current_chapter and current_chapter not in {current_unit, title}:
                        prefix.append(current_chapter)
                    if not prefix and current_chapter:
                        prefix.append(current_chapter)
                    heading_path = [*prefix, title]
                    last_heading_kind = "section"
            if skip_heading:
                continue
            bundle_seq += 1
            pending = _PendingChunk(
                unit=current_unit,
                chapter=current_chapter,
                section=current_section,
                heading_path=list(heading_path),
                bundle_id=bundle_id(),
            )
            continue

        continues_previous = bool(
            block.metadata.get("continues_prev")
            and pending.text
            and block.block_type == pending.block_type
        )
        if pending.text and not continues_previous and (
            block.page != pending.page
            or block.block_type != pending.block_type
            or block.block_type in _STRUCTURAL_TYPES
        ):
            flush()

        if not pending.text:
            pending.page = block.page
            pending.block_type = block.block_type
            pending.unit = current_unit
            pending.chapter = current_chapter
            pending.section = current_section
            pending.heading_path = list(heading_path)
            pending.bundle_id = bundle_id()
            pending.metadata = dict(block.metadata)
            last_heading_kind = ""
        pending.texts.append(text)

        if block.block_type in _STRUCTURAL_TYPES:
            flush()
        elif len(pending.text) >= max_chars:
            flush()

    flush()
    return chunks


def _build_outline_chunks(
    outlines: list[_UnitOutline],
    *,
    source_file: str,
    file_type: str,
    subject: str,
    grade: str,
    doc_id: str,
    textbook_profile: str = "language",
) -> list[dict]:
    return [
        {
            "text": outline.to_text(),
            "search_text": outline.to_text(),
            "doc_id": doc_id,
            "subject": subject,
            "grade": grade,
            "chapter": outline.title,
            "knowledge_point": "单元目录",
            "section_path": f"{outline.title} > 单元目录",
            "unit": outline.title,
            "chunk_type": "outline",
            "node_type": "unit_outline",
            "role": "outline",
            "textbook_profile": textbook_profile,
            "bundle_id": f"{doc_id}:outline:{outline.title}",
            "parent_id": "",
            "node_id": _stable_node_id(doc_id, "outline", outline.title, outline.page),
            "chunk_index": 0,
            "page": outline.page,
            "source_file": source_file,
            "file_type": file_type,
            "image_path": "",
            "raw_content": outline.to_text(),
            "parse_status": "ok",
            "visual_status": "",
            "visual_description": "",
        }
        for outline in outlines
    ]


def _build_stem_outline_chunks(
    outline: _StemOutline,
    *,
    source_file: str,
    file_type: str,
    subject: str,
    grade: str,
    doc_id: str,
    base_chapter: str,
) -> list[dict]:
    chunks = []
    book_title = base_chapter or f"{subject} {grade}".strip() or "全书目录"
    book_text = (
        f"【{book_title}｜全书目录】\n章节目录：\n"
        + "\n".join(chapter.title for chapter in outline.chapters)
    )
    chunks.append(
        _stem_outline_chunk(
            text=book_text,
            doc_id=doc_id,
            subject=subject,
            grade=grade,
            source_file=source_file,
            file_type=file_type,
            chapter=book_title,
            knowledge_point="全书目录",
            unit="",
            node_type="book_outline",
            page=outline.page,
        )
    )
    for chapter in outline.chapters:
        if chapter.sections:
            body = "包含小节：\n" + "\n".join(chapter.sections)
        else:
            body = "本章目录中未列出独立小节。"
        text = f"【{chapter.title}｜章节目录】\n{body}"
        chunks.append(
            _stem_outline_chunk(
                text=text,
                doc_id=doc_id,
                subject=subject,
                grade=grade,
                source_file=source_file,
                file_type=file_type,
                chapter=chapter.title,
                knowledge_point="章节目录",
                unit=chapter.title,
                node_type="chapter_outline",
                page=chapter.page or outline.page,
            )
        )
    return chunks


def _stem_outline_chunk(
    *,
    text: str,
    doc_id: str,
    subject: str,
    grade: str,
    source_file: str,
    file_type: str,
    chapter: str,
    knowledge_point: str,
    unit: str,
    node_type: str,
    page: int,
) -> dict:
    return {
        "text": text,
        "search_text": text,
        "doc_id": doc_id,
        "subject": subject,
        "grade": grade,
        "unit": unit,
        "chapter": chapter,
        "knowledge_point": knowledge_point,
        "section_path": f"{chapter} > {knowledge_point}",
        "chunk_type": "outline",
        "node_type": node_type,
        "role": "outline",
        "textbook_profile": "stem",
        "bundle_id": f"{doc_id}:outline:{node_type}:{chapter}",
        "parent_id": "",
        "node_id": _stable_node_id(doc_id, node_type, chapter, page),
        "chunk_index": 0,
        "page": page,
        "source_file": source_file,
        "file_type": file_type,
        "image_path": "",
        "raw_content": text,
        "parse_status": "ok",
        "visual_status": "",
        "visual_description": "",
    }


def _stable_node_id(doc_id: str, *parts: object) -> str:
    raw = "|".join(str(part) for part in (doc_id, *parts))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:24]


def _materialize_chunk(
    pending: _PendingChunk,
    *,
    source_file: str,
    file_type: str,
    subject: str,
    grade: str,
    max_chars: int,
    overlap: int,
    doc_id: str,
    textbook_profile: str = "language",
) -> list[dict]:
    header = _build_header(pending)
    separator = "\n" if header else ""
    available = max(80, max_chars - len(header) - len(separator))
    body = pending.text

    if pending.block_type in _STRUCTURAL_TYPES:
        parts = [body]
    elif len(body) <= available:
        parts = [body]
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=available,
            chunk_overlap=min(overlap, max(0, available // 4)),
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
            length_function=len,
        )
        parts = splitter.split_text(body)

    result = []
    role = _infer_role(pending)
    first_node_id = ""
    for part_index, part in enumerate(parts):
        part = part.strip()
        if not part:
            continue
        section_path = " > ".join(pending.heading_path)
        display_text = f"{header}{separator}{part}" if header else part
        search_text = _normalize_search_text(display_text, pending.block_type)
        node_id = _stable_node_id(
            doc_id,
            pending.bundle_id,
            pending.page,
            pending.block_type,
            part_index,
            part,
        )
        if part_index == 0:
            first_node_id = node_id
        parent_id = first_node_id if len(parts) > 1 and part_index > 0 else ""
        raw_content = str(pending.metadata.get("raw_content") or part)
        visual_status = ""
        if pending.block_type in {"image", "figure", "chart"}:
            caption = re.sub(
                r"【[^】]*】|\[图片:[^\]]*\]|\[图表:[^\]]*\]",
                "",
                display_text,
            ).strip()
            visual_status = "caption_only" if caption else "missing"
        parse_status = _math_parse_status(
            raw_content,
            search_text,
            pending.block_type,
        )
        result.append(
            {
                "text": display_text,
                "search_text": search_text,
                "doc_id": doc_id,
                "subject": subject,
                "grade": grade,
                "unit": pending.unit,
                "chapter": pending.chapter,
                "knowledge_point": pending.section or pending.chapter,
                "section_path": section_path,
                "chunk_type": pending.block_type,
                "node_type": pending.block_type,
                "role": role,
                "textbook_profile": textbook_profile,
                "bundle_id": pending.bundle_id,
                "parent_id": parent_id,
                "node_id": node_id,
                "chunk_index": 0,
                "page": pending.page,
                "source_file": source_file,
                "file_type": file_type,
                "image_path": pending.metadata.get("img_path", ""),
                "raw_content": raw_content,
                "parse_status": parse_status,
                "visual_status": visual_status,
                "visual_description": str(
                    pending.metadata.get("visual_description") or ""
                ),
                "reference_status": (
                    "unresolved"
                    if _UNRESOLVED_REFERENCE_RE.search(display_text)
                    else ""
                ),
            }
        )
    return result


def _infer_role(pending: _PendingChunk) -> str:
    if pending.block_type in {"equation", "formula"}:
        return "formula"
    if pending.block_type == "table":
        return "table"
    if pending.block_type in {"image", "figure", "chart"}:
        return "visual"
    section = _normalize_heading_text(pending.section)
    body = pending.text
    if _EXPERIMENT_TITLE_RE.match(section) or re.search(
        r"(?:实验目的|实验步骤|实验器材|实验现象|实验结论)", body
    ):
        return "experiment"
    if (
        _EXERCISE_TITLE_RE.match(section)
        or _EXERCISE_HEADING_RE.match(section)
        or _CIRCLED_EXERCISE_RE.match(section)
        or re.match(
        r"^\s*(?:做一做|练习[一二三四五六七八九十0-9]+)", body
        )
        or _EXERCISE_HEADING_RE.match(body.strip())
        or _CIRCLED_EXERCISE_RE.match(body.strip())
    ):
        return "exercise"
    if _RULE_TEXT_RE.search(body):
        return "rule"
    if _EXAMPLE_TEXT_RE.search(body):
        return "example"
    return "concept"


def _normalize_search_text(display_text: str, block_type: str) -> str:
    value = _normalize_math_text(
        display_text,
        aggressive=block_type in {"equation", "formula"},
    )
    return re.sub(r"[ \t]+", " ", value).strip()


def _normalize_math_text(text: str, *, aggressive: bool = False) -> str:
    value = str(text or "")
    value = re.sub(
        r"\\begin\s*\{array\}(?:\s*\{[^{}]*\})?",
        "",
        value,
    )
    value = re.sub(r"\\end\s*\{array\}", "", value)
    value = re.sub(r"\\(?:hline|quad|qquad|left|right|,|;|!)", " ", value)
    value = value.replace("\\\\", " | ")
    for _ in range(4):
        updated = re.sub(
            r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}",
            r"(\1)/(\2)",
            value,
        )
        if updated == value:
            break
        value = updated
    for command in ("text", "mathrm", "mathbf"):
        value = re.sub(
            rf"\\{command}\s*\{{([^{{}}]*)\}}",
            r"\1",
            value,
        )
    replacements = {
        r"\times": "×",
        r"\cdot": "·",
        r"\div": "÷",
        r"\le": "≤",
        r"\ge": "≥",
        r"\neq": "≠",
        r"\approx": "≈",
        r"\rho": "ρ",
        r"\pi": "π",
    }
    for source, target in replacements.items():
        value = value.replace(source, target)
    value = re.sub(r"_\s*\{([^{}]+)\}", r"_\1", value)
    value = re.sub(r"\^\s*\{([^{}]+)\}", r"^\1", value)
    value = value.replace("$", "")
    value = re.sub(r"\s*\|\s*([×÷·])", r"\1", value)
    value = re.sub(r"\s*([×÷·])\s*", r"\1", value)
    if aggressive:
        for _ in range(3):
            value = re.sub(r"(?<=\d)\s+(?=[\d.])", "", value)
            value = re.sub(r"(?<=\.)\s+(?=\d)", "", value)
    return value.strip()


def _math_parse_status(raw: str, normalized: str, block_type: str) -> str:
    if block_type not in {"equation", "formula"}:
        return "ok"
    if "\ufffd" in raw or raw.count("{") != raw.count("}"):
        return "uncertain"
    if re.search(r"\\(?:begin|frac|sqrt|sum|int|alpha|beta|theta|omega)", raw):
        return "normalized"
    if any(token in normalized for token in ("×", "÷", "=", "ρ", "π")) or any(
        token in raw for token in ("×", "÷", "=", r"\times", r"\frac")
    ):
        return "normalized"
    return "ok"


def _build_header(pending: _PendingChunk) -> str:
    labels = [
        item
        for item in (*pending.heading_path, _type_label(pending.block_type))
        if item
    ]
    return f"【{'｜'.join(dict.fromkeys(labels))}】" if labels else ""


def _type_label(block_type: str) -> str:
    return {
        "table": "表格",
        "equation": "公式",
        "image": "图片",
        "figure": "图片",
        "chart": "图表",
        "list": "列表",
        "code": "代码",
    }.get(block_type, "")


class _HtmlTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self.parts.append(text)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in {"tr", "p", "li"}:
            self.parts.append("\n")
        elif tag.lower() in {"td", "th"}:
            self.parts.append("\t")


def _html_to_text(value: str) -> str:
    if "<" not in value or ">" not in value:
        return re.sub(r"[ \t]+", " ", value).strip()
    parser = _HtmlTextParser()
    parser.feed(value)
    text = "".join(parser.parts)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
