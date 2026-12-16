"""MinerU structured-output ingestion and heading-aware chunking."""

from __future__ import annotations

import json
import re
import uuid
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
_STRUCTURAL_TYPES = {"table", "equation", "formula", "image", "figure"}
_FURNITURE_TYPES = {"header", "footer", "page_number", "page_header", "page_footer"}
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
class _PendingChunk:
    texts: list[str] = field(default_factory=list)
    block_type: str = "text"
    page: int = 0
    unit: str = ""
    chapter: str = ""
    section: str = ""
    heading_path: list[str] = field(default_factory=list)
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

    outlines, outline_pages = _extract_unit_outlines(blocks)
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
            if key in {"img_path", "bbox", "table_body", "text_format", "raw_type"}
        }
        metadata["raw_type"] = str(item.get("type", "text")).lower()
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

    if block_type in {"image", "figure"}:
        caption = _join_values(
            item.get("image_caption")
            or item.get("caption")
            or item.get("text")
        )
        nested_content = _content_to_text(item.get("content")).strip()
        image_path = str(
            item.get("img_path")
            or item.get("image_path")
            or item.get("asset_path")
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
) -> list[dict]:
    outlines = outlines or []
    outline_pages = outline_pages or set()
    chunks: list[dict] = _build_outline_chunks(
        outlines,
        source_file=source_file,
        file_type=file_type,
        subject=subject,
        grade=grade,
        doc_id=doc_id,
    )
    current_unit = ""
    current_chapter = base_chapter
    current_section = ""
    heading_path: list[str] = [base_chapter] if base_chapter else []
    last_heading_kind = ""
    pending = _PendingChunk(
        unit=current_unit,
        chapter=current_chapter,
        section=current_section,
        heading_path=list(heading_path),
    )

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
                )
            )
        pending = _PendingChunk(
            unit=current_unit,
            chapter=current_chapter,
            section=current_section,
            heading_path=list(heading_path),
        )

    for block in blocks:
        if block.block_type == "furniture" or block.page in outline_pages:
            continue
        text = re.sub(r"\x00", "", block.text).strip()
        if not text or _PAGE_NOISE_RE.fullmatch(text):
            continue

        if block.block_type == "heading" or (
            block.block_type in _TEXT_TYPES and block.level > 0
        ):
            flush()
            level = block.level or 1
            title = _normalize_heading_text(text)
            if not title or title == "#":
                continue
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
                # MinerU commonly emits the author line as a second level-1
                # doc_title immediately after the lesson title.
                continue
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
            continue

        if pending.text and (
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
) -> list[dict]:
    return [
        {
            "text": outline.to_text(),
            "doc_id": doc_id,
            "subject": subject,
            "grade": grade,
            "chapter": outline.title,
            "knowledge_point": "单元目录",
            "section_path": f"{outline.title} > 单元目录",
            "unit": outline.title,
            "chunk_type": "outline",
            "chunk_index": 0,
            "page": outline.page,
            "source_file": source_file,
            "file_type": file_type,
            "image_path": "",
        }
        for outline in outlines
    ]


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
    for part in parts:
        part = part.strip()
        if not part:
            continue
        section_path = " > ".join(pending.heading_path)
        result.append(
            {
                "text": f"{header}{separator}{part}" if header else part,
                "doc_id": doc_id,
                "subject": subject,
                "grade": grade,
                "unit": pending.unit,
                "chapter": pending.chapter,
                "knowledge_point": pending.section or pending.chapter,
                "section_path": section_path,
                "chunk_type": pending.block_type,
                "chunk_index": 0,
                "page": pending.page,
                "source_file": source_file,
                "file_type": file_type,
                "image_path": pending.metadata.get("img_path", ""),
            }
        )
    return result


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
