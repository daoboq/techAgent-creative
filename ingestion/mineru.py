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
_HEADING_TYPES = {"title", "heading", "header"}
_TEXT_TYPES = {"text", "paragraph", "list", "code"}
_STRUCTURAL_TYPES = {"table", "equation", "formula", "image", "figure"}


@dataclass
class _MineruBlock:
    block_type: str
    text: str
    page: int
    level: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _PendingChunk:
    texts: list[str] = field(default_factory=list)
    block_type: str = "text"
    page: int = 0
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
        level = _block_level(item)
        metadata = {
            key: value
            for key, value in item.items()
            if key in {"img_path", "bbox", "table_body", "text_format"}
        }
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
) -> list[dict]:
    chunks: list[dict] = []
    current_chapter = base_chapter
    current_section = ""
    heading_path: list[str] = [base_chapter] if base_chapter else []
    pending = _PendingChunk(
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
            chapter=current_chapter,
            section=current_section,
            heading_path=list(heading_path),
        )

    for block in blocks:
        text = re.sub(r"\x00", "", block.text).strip()
        if not text or _PAGE_NOISE_RE.fullmatch(text):
            continue

        if block.block_type == "heading" or (
            block.block_type in _TEXT_TYPES and block.level > 0
        ):
            flush()
            level = block.level or 1
            title = re.sub(r"\s+", " ", text).strip()
            if level <= 1 and not base_chapter:
                current_chapter = title
                current_section = ""
                heading_path = [title]
            else:
                current_section = title
                heading_path = heading_path[: max(1, level - 1)]
                if not heading_path:
                    heading_path = [current_chapter] if current_chapter else []
                if title not in heading_path:
                    heading_path.append(title)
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
            pending.chapter = current_chapter
            pending.section = current_section
            pending.heading_path = list(heading_path)
            pending.metadata = dict(block.metadata)
        pending.texts.append(text)

        if block.block_type in _STRUCTURAL_TYPES:
            flush()
        elif len(pending.text) >= max_chars:
            flush()

    flush()
    return chunks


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
