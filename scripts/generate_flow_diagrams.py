"""Generate editable and rendered teachAgent flow diagrams from one source model."""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "diagrams"


COLORS = {
    "entry": ("#e1eee7", "#3f7f66", "#1e5b49"),
    "api": ("#f7e4d8", "#c57651", "#934f35"),
    "graph": ("#ece5f2", "#80679a", "#5d4977"),
    "node": ("#e5edf2", "#557b90", "#355b70"),
    "decision": ("#f4ead6", "#be9a59", "#80632e"),
    "llm": ("#e9dff2", "#75578f", "#56376f"),
    "langchain": ("#e8e6f0", "#706b91", "#504b73"),
    "store": ("#dcebe3", "#347960", "#1c5e48"),
    "external": ("#f6e1d9", "#ba6a50", "#8c4833"),
    "process": ("#e9eeeb", "#718078", "#4b5a52"),
    "warning": ("#f5e8df", "#b7684d", "#8a4530"),
}

EDGE_COLORS = {
    "flow": ("#596b62", ""),
    "data": ("#2f7860", ""),
    "llm": ("#76558f", ""),
    "conditional": ("#b4883d", "6 5"),
    "retry": ("#c87153", "7 5"),
    "async": ("#547b91", "5 5"),
    "state": ("#8a6f4d", ""),
}


@dataclass
class Node:
    id: str
    title: str
    detail: str
    x: int
    y: int
    width: int
    height: int
    kind: str
    group: str
    badge: str = ""


@dataclass
class Group:
    id: str
    title: str
    subtitle: str
    x: int
    y: int
    width: int
    height: int


@dataclass
class Edge:
    id: str
    source: str
    target: str
    label: str = ""
    kind: str = "flow"
    via: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class Page:
    id: str
    title: str
    subtitle: str
    width: int
    height: int
    groups: list[Group]
    nodes: list[Node]
    edges: list[Edge]


def node_map(page: Page) -> dict[str, Node]:
    return {node.id: node for node in page.nodes}


def group_map(page: Page) -> dict[str, Group]:
    return {group.id: group for group in page.groups}


def _anchor(source: Node, target: Node, first: tuple[int, int] | None = None) -> tuple[float, float]:
    sx, sy = source.x + source.width / 2, source.y + source.height / 2
    tx, ty = first if first else (target.x + target.width / 2, target.y + target.height / 2)
    dx, dy = tx - sx, ty - sy
    if abs(dx) >= abs(dy) * 0.9:
        return (source.x + source.width, sy) if dx >= 0 else (source.x, sy)
    return (sx, source.y + source.height) if dy >= 0 else (sx, source.y)


def _target_anchor(source: Node, target: Node, last: tuple[int, int] | None = None) -> tuple[float, float]:
    sx, sy = last if last else (source.x + source.width / 2, source.y + source.height / 2)
    tx, ty = target.x + target.width / 2, target.y + target.height / 2
    dx, dy = tx - sx, ty - sy
    if abs(dx) >= abs(dy) * 0.9:
        return (target.x, ty) if dx >= 0 else (target.x + target.width, ty)
    return (tx, target.y) if dy >= 0 else (tx, target.y + target.height)


def _midpoint(start: tuple[float, float], c1: tuple[float, float], c2: tuple[float, float], end: tuple[float, float]) -> tuple[float, float]:
    return (
        (start[0] + 3 * c1[0] + 3 * c2[0] + end[0]) / 8,
        (start[1] + 3 * c1[1] + 3 * c2[1] + end[1]) / 8,
    )


def _edge_geometry(edge: Edge, nodes: dict[str, Node]):
    source, target = nodes[edge.source], nodes[edge.target]
    first = edge.via[0] if edge.via else None
    last = edge.via[-1] if edge.via else None
    start = _anchor(source, target, first)
    end = _target_anchor(source, target, last)
    if edge.via:
        points = [start, *edge.via, end]
        middle = points[len(points) // 2]
        return points, middle
    dx, dy = end[0] - start[0], end[1] - start[1]
    if abs(dx) >= abs(dy) * 0.9:
        c1, c2 = (start[0] + dx * 0.45, start[1]), (end[0] - dx * 0.45, end[1])
    else:
        c1, c2 = (start[0], start[1] + dy * 0.45), (end[0], end[1] - dy * 0.45)
    return [start, c1, c2, end], _midpoint(start, c1, c2, end)


def _svg_text_lines(text: str, x: float, y: float, max_width: int, line_height: int = 17, font_size: int = 12):
    limit = max(8, int(max_width / (font_size * 0.9)))
    lines: list[str] = []
    for paragraph in text.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for token in paragraph.split(" "):
            candidate = f"{current} {token}".strip()
            if len(candidate) <= limit:
                current = candidate
            else:
                if current:
                    lines.append(current)
                current = token
        if current:
            lines.append(current)
    return "".join(
        f'<text x="{x}" y="{y + index * line_height}" class="node-detail">{escape(line)}</text>'
        for index, line in enumerate(lines[:3])
    )


def render_svg(page: Page) -> str:
    nodes = node_map(page)
    groups = {group.id: group for group in page.groups}
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{page.width}" height="{page.height}" viewBox="0 0 {page.width} {page.height}">',
        """<defs>
  <filter id="shadow" x="-20%" y="-20%" width="140%" height="150%">
    <feDropShadow dx="0" dy="5" stdDeviation="7" flood-color="#26362e" flood-opacity="0.12"/>
  </filter>
  <pattern id="dots" width="24" height="24" patternUnits="userSpaceOnUse">
    <circle cx="1" cy="1" r="1" fill="#668177" opacity="0.10"/>
  </pattern>
  <marker id="arrow-flow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="#596b62"/></marker>
  <marker id="arrow-data" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="#2f7860"/></marker>
  <marker id="arrow-llm" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="#76558f"/></marker>
  <marker id="arrow-conditional" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="#b4883d"/></marker>
  <marker id="arrow-retry" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="#c87153"/></marker>
  <marker id="arrow-async" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="#547b91"/></marker>
  <marker id="arrow-state" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0,0 L9,4.5 L0,9 Z" fill="#8a6f4d"/></marker>
  <style>
    .node-title { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 16px; font-weight: 700; fill: #17221d; }
    .node-detail { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 12px; fill: #54635c; }
    .group-title { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 17px; font-weight: 700; fill: #1f513f; letter-spacing: 1px; }
    .group-subtitle { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 11px; fill: #7a867f; }
    .edge-label { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 11px; font-weight: 600; fill: #4d5c54; }
    .badge { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 9px; font-weight: 700; fill: #ffffff; letter-spacing: .5px; }
    .page-title { font-family: Georgia, "Noto Serif SC", "Songti SC", serif; font-size: 34px; font-weight: 600; fill: #17221d; }
    .page-subtitle { font-family: "Microsoft YaHei", "PingFang SC", sans-serif; font-size: 14px; fill: #68766e; }
  </style>
</defs>""",
        f'<rect width="{page.width}" height="{page.height}" fill="#f4f0e7"/>',
        f'<rect width="{page.width}" height="{page.height}" fill="url(#dots)"/>',
        '<circle cx="{0}" cy="0" r="320" fill="#c87153" opacity="0.035"/>'.format(page.width - 120),
        f'<text x="52" y="58" class="page-title">{escape(page.title)}</text>',
        f'<text x="54" y="87" class="page-subtitle">{escape(page.subtitle)}</text>',
        f'<line x1="52" y1="107" x2="{page.width - 52}" y2="107" stroke="#d6cec0" stroke-width="1"/>',
    ]

    for group in page.groups:
        parts.append(
            f'<rect x="{group.x}" y="{group.y}" width="{group.width}" height="{group.height}" rx="22" '
            'fill="#fffdf8" fill-opacity="0.52" stroke="#cfc7b9" stroke-width="1.2" stroke-dasharray="7 6"/>'
        )
        parts.append(f'<text x="{group.x + 20}" y="{group.y + 30}" class="group-title">{escape(group.title)}</text>')
        parts.append(f'<text x="{group.x + 20}" y="{group.y + 49}" class="group-subtitle">{escape(group.subtitle)}</text>')

    for edge in page.edges:
        geometry, label_pos = _edge_geometry(edge, nodes)
        color, dash = EDGE_COLORS[edge.kind]
        if edge.via:
            path = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in geometry)
        else:
            start, c1, c2, end = geometry
            path = f"M {start[0]:.1f},{start[1]:.1f} C {c1[0]:.1f},{c1[1]:.1f} {c2[0]:.1f},{c2[1]:.1f} {end[0]:.1f},{end[1]:.1f}"
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2.1"{dash_attr} '
            f'marker-end="url(#arrow-{edge.kind})" opacity="0.92"/>'
        )
        if edge.label:
            width = min(240, max(68, len(edge.label) * 7.5 + 18))
            x, y = label_pos
            parts.append(
                f'<g><rect x="{x - width / 2:.1f}" y="{y - 13:.1f}" width="{width:.1f}" height="22" rx="8" '
                'fill="#fffdf8" stroke="#ded8cd" stroke-width="0.8"/>'
                f'<text x="{x:.1f}" y="{y + 2:.1f}" text-anchor="middle" class="edge-label">{escape(edge.label)}</text></g>'
            )

    for node in page.nodes:
        fill, stroke, text_color = COLORS[node.kind]
        if node.kind == "decision":
            points = (
                f"{node.x + node.width / 2},{node.y} {node.x + node.width},{node.y + node.height / 2} "
                f"{node.x + node.width / 2},{node.y + node.height} {node.x},{node.y + node.height / 2}"
            )
            parts.append(
                f'<polygon points="{points}" fill="{fill}" stroke="{stroke}" stroke-width="1.8" filter="url(#shadow)"/>'
            )
        elif node.kind in {"store", "external"}:
            dash = ' stroke-dasharray="6 5"' if node.kind == "external" else ""
            parts.append(
                f'<rect x="{node.x}" y="{node.y}" width="{node.width}" height="{node.height}" rx="20" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.8"{dash} filter="url(#shadow)"/>'
            )
        else:
            dash = ' stroke-dasharray="6 5"' if node.kind == "external" else ""
            parts.append(
                f'<rect x="{node.x}" y="{node.y}" width="{node.width}" height="{node.height}" rx="14" '
                f'fill="{fill}" stroke="{stroke}" stroke-width="1.6"{dash} filter="url(#shadow)"/>'
            )
        parts.append(
            f'<text x="{node.x + 16}" y="{node.y + 27}" style="font-family:Microsoft YaHei;font-size:16px;font-weight:700;fill:{text_color}">'
            f'{escape(node.title)}</text>'
        )
        parts.append(_svg_text_lines(node.detail, node.x + 16, node.y + 48, node.width - 32, 17, 12))
        if node.badge:
            badge_width = max(38, len(node.badge) * 7 + 16)
            bx = node.x + node.width - badge_width - 9
            parts.append(
                f'<rect x="{bx}" y="{node.y + 9}" width="{badge_width}" height="19" rx="9" fill="{stroke}"/>'
                f'<text x="{bx + badge_width / 2}" y="{node.y + 22.5}" text-anchor="middle" class="badge">{escape(node.badge)}</text>'
            )

    legend_x = 52
    legend_y = page.height - 86
    entries = [
        ("entry", "入口"),
        ("node", "处理节点"),
        ("llm", "LLM 调用"),
        ("store", "数据存储"),
        ("external", "外部组件"),
        ("decision", "条件判断"),
    ]
    count = len(entries)
    span = 132
    parts.append(
        f'<rect x="{legend_x}" y="{legend_y}" width="{count * span + 26}" height="50" rx="14" '
        'fill="#fffdf8" stroke="#d9d2c6"/>'
    )
    for index, (kind, label) in enumerate(entries):
        fill, stroke, _ = COLORS[kind]
        x = legend_x + 14 + index * span
        parts.append(f'<rect x="{x}" y="{legend_y + 17}" width="20" height="15" rx="4" fill="{fill}" stroke="{stroke}"/>')
        parts.append(
            f'<text x="{x + 28}" y="{legend_y + 30}" style="font-family:Microsoft YaHei;font-size:11px;fill:#4c5b53">{escape(label)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _drawio_label(title: str, detail: str) -> str:
    detail_html = "<br>".join(escape(part) for part in detail.split("\n"))
    return f"<b>{escape(title)}</b><br><span style='font-size:11px'>{detail_html}</span>"


def _drawio_style(kind: str, page: Page, node: Node) -> str:
    fill, stroke, font = COLORS[kind]
    if kind == "decision":
        return (
            f"rhombus;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
            f"fontColor={font};fontSize=13;strokeWidth=1.5;"
        )
    dash = "dashed=1;" if kind == "external" else ""
    return (
        f"rounded=1;arcSize=16;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};"
        f"fontColor={font};verticalAlign=middle;align=left;spacingLeft=12;spacingRight=10;"
        f"strokeWidth=1.5;{dash}"
    )


def render_drawio(pages: list[Page]) -> str:
    diagrams = []
    for page in pages:
        nodes = node_map(page)
        cells = [
            '<mxCell id="0" />',
            '<mxCell id="1" parent="0" />',
            (
                f'<mxCell id="{page.id}-title" value="{escape(page.title)}" '
                'style="text;html=1;align=left;verticalAlign=middle;fontSize=28;fontStyle=1;fontColor=#17221d;" '
                'vertex="1" parent="1"><mxGeometry x="40" y="20" width="900" height="40" as="geometry" /></mxCell>'
            ),
            (
                f'<mxCell id="{page.id}-subtitle" value="{escape(page.subtitle)}" '
                'style="text;html=1;align=left;verticalAlign=middle;fontSize=12;fontColor=#68766e;" '
                'vertex="1" parent="1"><mxGeometry x="42" y="62" width="1300" height="28" as="geometry" /></mxCell>'
            ),
        ]
        for group in page.groups:
            cells.append(
                f'<mxCell id="{page.id}-group-{group.id}" value="{escape(group.title)}" '
                'style="rounded=1;arcSize=8;whiteSpace=wrap;html=1;fillColor=#fffdf8;fillOpacity=50;'
                'strokeColor=#cfc7b9;dashed=1;verticalAlign=top;align=left;spacingLeft=16;spacingTop=9;'
                'fontSize=15;fontStyle=1;fontColor=#1f513f;container=1;pointerEvents=0;" '
                'vertex="1" parent="1">'
                f'<mxGeometry x="{group.x}" y="{group.y}" width="{group.width}" height="{group.height}" as="geometry" />'
                "</mxCell>"
            )
        for node in page.nodes:
            parent_group = next(group for group in page.groups if group.id == node.group)
            cells.append(
                f'<mxCell id="{page.id}-{node.id}" value="{escape(_drawio_label(node.title, node.detail))}" '
                f'style="{_drawio_style(node.kind, page, node)}" vertex="1" '
                f'parent="{page.id}-group-{parent_group.id}">'
                f'<mxGeometry x="{node.x - parent_group.x}" y="{node.y - parent_group.y}" '
                f'width="{node.width}" height="{node.height}" as="geometry" />'
                "</mxCell>"
            )
        for edge in page.edges:
            color, dash = EDGE_COLORS[edge.kind]
            dash_style = "dashed=1;" if dash else ""
            points = ""
            if edge.via:
                points = (
                    '<Array as="points">'
                    + "".join(f'<mxPoint x="{x}" y="{y}" />' for x, y in edge.via)
                    + "</Array>"
                )
            cells.append(
                f'<mxCell id="{page.id}-{edge.id}" value="{escape(edge.label)}" '
                f'style="edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;'
                f'strokeColor={color};strokeWidth=1.8;endArrow=block;endFill=1;endSize=7;fontSize=10;'
                f'labelBackgroundColor=#fffdf8;{dash_style}" edge="1" parent="1" '
                f'source="{page.id}-{edge.source}" target="{page.id}-{edge.target}">'
                f'<mxGeometry relative="1" as="geometry">{points}</mxGeometry>'
                "</mxCell>"
            )
        diagrams.append(
            f'<diagram id="{page.id}" name="{escape(page.title)}">'
            f'<mxGraphModel dx="1600" dy="1000" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
            f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{page.width}" pageHeight="{page.height}" '
            'math="0" shadow="0"><root>'
            + "".join(cells)
            + "</root></mxGraphModel></diagram>"
        )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<mxfile host="teachAgent" version="1.0">'
        + "".join(diagrams)
        + "</mxfile>"
    )


def overview_page() -> Page:
    groups = [
        Group("access", "交互与入口", "Web UI  ·  FastAPI  ·  CLI", 40, 120, 430, 350),
        Group("online", "在线 RAG 问答", "会话 · LangGraph · SSE · 业务记录", 500, 120, 1040, 600),
        Group("ingestion", "知识入库", "MinerU · 清洗 · 切片 · Embedding", 40, 750, 930, 610),
        Group("evaluation", "质量评估", "数据集 · RAGAS · 检索评估", 1000, 750, 1140, 610),
    ]
    nodes = [
        Node("web", "Web 工作台", "问答 / 文档 / 评估页面", 70, 200, 160, 82, "entry", "access"),
        Node("cli", "teachAgent CLI", "启动、上传、问答与评估", 260, 200, 175, 82, "entry", "access"),
        Node("api", "FastAPI", "REST + SSE + 静态资源", 115, 340, 270, 90, "api", "access"),
        Node("rag", "RAGService", "会话解析、流式队列、最终响应", 540, 230, 260, 100, "node", "online"),
        Node("graph", "LangGraph StateGraph", "分类 → 检索 → 重排 → 门控 → 生成", 850, 220, 320, 115, "graph", "online", "LangGraph"),
        Node("llm", "ChatOpenAI", "DeepSeek 或其他 OpenAI 兼容模型", 1280, 210, 210, 105, "llm", "online", "LLM"),
        Node("sse", "SSE 输出", "status / token / done / error", 540, 410, 260, 90, "node", "online"),
        Node("memory", "MemorySaver", "thread_id = session_id", 850, 410, 320, 82, "state" if False else "graph", "online"),
        Node("retrieval", "检索栈", "Milvus COSINE + BM25 + RRF + CrossEncoder", 850, 565, 320, 95, "store", "online"),
        Node("mysql_qa", "MySQL 业务记录", "qa_records / auto_eval_samples", 1280, 400, 210, 105, "store", "online"),
        Node("upload", "上传 / SQL 导入 API", "PDF · JSON · MD · TXT · MySQL", 70, 830, 260, 90, "api", "ingestion"),
        Node("doc_service", "DocumentService", "保存原件、创建记录、更新状态", 70, 960, 260, 100, "node", "ingestion"),
        Node("mineru", "MinerU 转换", "版面、OCR、表格、公式、图片", 380, 830, 250, 105, "external", "ingestion", "OPEN SOURCE"),
        Node("mineru_out", "MinerU 输出", "middle_json / markdown / images", 380, 970, 250, 100, "store", "ingestion"),
        Node("langchain_loader", "LangChain Loaders", "PyPDF / Text / Markdown", 680, 830, 240, 100, "langchain", "ingestion", "LangChain"),
        Node("clean_chunk", "清洗与切片", "Normalize · Denoise · Splitter", 680, 970, 240, 100, "langchain", "ingestion", "LangChain"),
        Node("embedding", "BGE Embedding", "documents / query 向量化", 380, 1130, 250, 95, "node", "ingestion", "LOCAL"),
        Node("milvus", "Milvus Lite", "稠密向量 + COSINE", 70, 1130, 260, 95, "store", "ingestion"),
        Node("bm25", "BM25 索引", "稀疏检索，插入后重建", 70, 1250, 260, 80, "store", "ingestion"),
        Node("mysql_docs", "MySQL documents", "状态、切片数、文件路径", 380, 1260, 250, 80, "store", "ingestion"),
        Node("eval_api", "API / CLI", "手动测试集或历史样本", 1040, 830, 230, 90, "api", "evaluation"),
        Node("dataset", "Dataset Builder", "文件 / QA / 自动样本 / Live RAG", 1380, 830, 260, 100, "node", "evaluation"),
        Node("ragas", "RAGAS Evaluator", "Faithfulness · Relevancy · Context", 1710, 830, 250, 100, "node", "evaluation", "RAGAS"),
        Node("eval_llm", "OpenAI Client", "RAGAS 指标判分", 2010, 830, 120, 100, "llm", "evaluation", "LLM"),
        Node("eval_embed", "Embedding", "answer_relevancy", 1710, 980, 250, 95, "node", "evaluation", "LOCAL"),
        Node("mysql_samples", "MySQL 样本", "qa_records / auto_eval_samples", 1380, 980, 260, 95, "store", "evaluation"),
        Node("retrieval_eval", "检索评估", "Recall / MRR / nDCG / Gate", 1040, 980, 230, 95, "node", "evaluation"),
        Node("eval_records", "MySQL evaluation_records", "聚合分数 + 样本 + 配置快照", 1710, 1130, 250, 100, "store", "evaluation"),
        Node("test_files", "测试集文件", "JSON / JSONL", 1040, 1130, 230, 90, "store", "evaluation"),
    ]
    edges = [
        Edge("e-web-api", "web", "api", "HTTP / SSE", "async"),
        Edge("e-cli-api", "cli", "api", "REST"),
        Edge("e-api-rag", "api", "rag", "ask / ask-stream"),
        Edge("e-api-doc", "api", "upload", "documents API"),
        Edge("e-rag-graph", "rag", "graph", "ainvoke / astream"),
        Edge("e-graph-llm", "graph", "llm", "LLM prompt"),
        Edge("e-graph-retrieval", "graph", "retrieval", "hybrid search / rerank", "data"),
        Edge("e-graph-sse", "graph", "sse", "token queue", "async"),
        Edge("e-sse-web", "sse", "web", "streaming answer", "async", [(500, 455), (440, 240)]),
        Edge("e-graph-memory", "graph", "memory", "conversation_history", "state"),
        Edge("e-rag-mysql", "rag", "mysql_qa", "QA + auto sample", "data"),
        Edge("e-upload-doc", "upload", "doc_service", "file bytes"),
        Edge("e-doc-mineru", "doc_service", "mineru", "PDF + strategy=mineru"),
        Edge("e-doc-loader", "doc_service", "langchain_loader", "normal files"),
        Edge("e-mineru-out", "mineru", "mineru_out", "ZIP extraction", "data"),
        Edge("e-mineru-chunk", "mineru_out", "clean_chunk", "JSON / Markdown", "data"),
        Edge("e-loader-clean", "langchain_loader", "clean_chunk", "Document[]", "data"),
        Edge("e-clean-embed", "clean_chunk", "embedding", "structured chunks"),
        Edge("e-embed-milvus", "embedding", "milvus", "vectors", "data"),
        Edge("e-milvus-bm25", "milvus", "bm25", "rebuild", "data"),
        Edge("e-doc-mysql", "doc_service", "mysql_docs", "status", "data"),
        Edge("e-eval-api-dataset", "eval_api", "dataset", "questions / samples"),
        Edge("e-dataset-ragas", "dataset", "ragas", "Dataset"),
        Edge("e-ragas-llm", "ragas", "eval_llm", "metric prompts", "llm"),
        Edge("e-ragas-embed", "ragas", "eval_embed", "embeddings"),
        Edge("e-ragas-record", "ragas", "eval_records", "scores", "data"),
        Edge("e-mysql-samples", "mysql_samples", "dataset", "historical Q/A", "data"),
        Edge("e-files-dataset", "test_files", "dataset", "JSON / JSONL", "data"),
        Edge("e-retrieval-eval", "retrieval_eval", "retrieval", "same vector stack", "data"),
    ]
    return Page(
        "overview",
        "teachAgent · 整体项目数据流",
        "在线问答、LangGraph 编排、MinerU 知识入库、MySQL/Milvus 持久化与 RAGAS 质量闭环",
        2200,
        1420,
        groups,
        nodes,
        edges,
    )


def langgraph_page() -> Page:
    groups = [
        Group("request", "请求与会话", "FastAPI / RAGService / State", 40, 120, 400, 1430),
        Group("classify", "classify", "规则优先，LLM 兜底", 480, 120, 480, 1430),
        Group("retrieve", "retrieve", "策略选择、混合召回与增强查询", 1000, 120, 580, 1430),
        Group("quality", "rerank + gate", "本地重排、质量门控与纠正规划", 1620, 120, 420, 1430),
        Group("generate", "generate", "普通生成、复杂合成、拒答与收尾", 2080, 120, 520, 1430),
        Group("output", "流式与持久化", "SSE / MySQL / MemorySaver", 2640, 120, 320, 1430),
    ]
    nodes = [
        Node("ui", "Web UI / CLI", "POST /api/v1/rag/ask-stream", 70, 200, 340, 80, "entry", "request"),
        Node("api", "FastAPI API", "AskRequest → RAGService", 70, 320, 340, 85, "api", "request"),
        Node("service", "RAGService", "session_id · queue_id · initial state", 70, 445, 340, 105, "node", "request"),
        Node("state", "RAGState + StateGraph", "Thread state / retry / decision", 70, 595, 340, 100, "graph", "request", "LangGraph"),
        Node("checkpoint", "MemorySaver", "checkpoint by thread_id", 70, 735, 340, 80, "graph", "request", "LangGraph"),
        Node("sse", "SSE queue", "RAGService consumes generated tokens", 70, 855, 340, 95, "node", "request"),
        Node("mysql", "MySQL", "qa_records / auto_eval_samples", 70, 990, 340, 95, "store", "request"),
        Node("classify", "classify", "意图 + 复杂度", 510, 280, 250, 90, "node", "classify"),
        Node("keyword", "关键词匹配", "greeting / command / educational", 760, 280, 180, 90, "node", "classify"),
        Node("llm_intent", "LLM 意图兜底", "ChatOpenAI · JSON intent", 760, 410, 180, 105, "llm", "classify", "LLM"),
        Node("rule_complex", "复杂度规则", "simple / medium / complex", 510, 430, 250, 90, "node", "classify"),
        Node("llm_complex", "LLM 复杂度兜底", "ChatOpenAI structured JSON", 760, 555, 180, 105, "llm", "classify", "LLM"),
        Node("intent_decision", "教育类问题？", "intent == educational", 550, 720, 370, 120, "decision", "classify"),
        Node("retrieve", "retrieve", "候选召回，不做质量判断", 1030, 280, 250, 90, "node", "retrieve"),
        Node("strategy", "select_strategy", "direct / multi_query / decomposition", 1310, 280, 240, 90, "node", "retrieve"),
        Node("direct", "直接混合检索", "simple / retry direct", 1030, 440, 240, 85, "node", "retrieve"),
        Node("multi", "多查询检索", "medium：原问题 + variants", 1310, 440, 240, 85, "node", "retrieve"),
        Node("decomp", "问题分解", "complex：sub_queries", 1030, 565, 240, 85, "node", "retrieve"),
        Node("expand_llm", "查询增强 LLM", "multi-query / decompose / HyDE / step-back", 1310, 565, 240, 100, "llm", "retrieve", "LLM"),
        Node("hybrid", "hybrid_search", "dense + sparse + RRF", 1170, 725, 280, 90, "node", "retrieve"),
        Node("milvus", "Milvus Lite", "query embedding · COSINE", 1030, 865, 240, 90, "store", "retrieve"),
        Node("bm25", "BM25", "local corpus · bigram tokenize", 1310, 865, 240, 90, "store", "retrieve"),
        Node("candidates", "候选 docs", "metadata + source_sub_query", 1170, 1005, 280, 80, "store", "retrieve"),
        Node("rerank", "rerank", "单阶段或子问题感知重排", 1660, 330, 340, 95, "node", "quality"),
        Node("crossencoder", "CrossEncoder", "BAAI/bge-reranker-base · local", 1660, 470, 340, 90, "node", "quality", "LOCAL"),
        Node("gate", "retrieval_gate", "accept / retry / abstain", 1700, 625, 260, 130, "decision", "quality"),
        Node("retry", "retry_planner", "query variants / HyDE / Step-Back / complex_repair", 1660, 820, 340, 100, "node", "quality"),
        Node("abstain", "abstain", "固定拒答，不调用回答 LLM", 1660, 985, 340, 85, "warning", "quality"),
        Node("generate", "generate", "门控通过后才执行", 2120, 320, 300, 90, "node", "generate"),
        Node("normal_llm", "普通回答流", "ChatOpenAI.astream · context + history", 2120, 460, 300, 100, "llm", "generate", "LLM"),
        Node("complex", "复杂问题分支", "complex + sub_queries >= 2", 2120, 610, 300, 85, "node", "generate"),
        Node("sub_llm", "子答案生成 ×N", "ChatOpenAI · parallel · 512 tokens", 2120, 745, 300, 100, "llm", "generate", "LLM"),
        Node("synth_llm", "最终合成", "ChatOpenAI · 4096 tokens", 2120, 890, 300, 90, "llm", "generate", "LLM"),
        Node("finalize", "finalize", "裁剪 conversation_history", 2120, 1035, 300, 85, "node", "generate"),
        Node("chitchat", "chitchat", "无知识库上下文，ChatOpenAI 流式回答", 2120, 1180, 300, 85, "llm", "generate", "LLM"),
        Node("end", "END", "图执行结束", 2480, 1180, 80, 85, "entry", "generate"),
        Node("sse_out", "SSE status/token/done", "实时推送回答", 2670, 320, 250, 95, "node", "output"),
        Node("response", "RAGService finalize", "references · latency · record_id", 2670, 465, 250, 100, "node", "output"),
        Node("mysql_out", "MySQL 持久化", "QA record + accepted sample", 2670, 615, 250, 100, "store", "output"),
        Node("memory_out", "MemorySaver", "session history / checkpoint", 2670, 765, 250, 90, "graph", "output", "LangGraph"),
    ]
    edges = [
        Edge("l-ui-api", "ui", "api", "request"),
        Edge("l-api-service", "api", "service", "AskRequest"),
        Edge("l-service-state", "service", "state", "initial_state + thread_id"),
        Edge("l-state-classify", "state", "classify", "entry point", "flow", [(980, 360)]),
        Edge("l-classify-keyword", "classify", "keyword", "first layer"),
        Edge("l-keyword-llm", "keyword", "llm_intent", "no match", "conditional"),
        Edge("l-classify-complex", "classify", "rule_complex", "educational"),
        Edge("l-rule-llm", "rule_complex", "llm_complex", "medium / conflict", "conditional"),
        Edge("l-classify-decision", "classify", "intent_decision", "intent + complexity"),
        Edge("l-decision-retrieve", "intent_decision", "retrieve", "educational"),
        Edge("l-decision-chitchat", "intent_decision", "chitchat", "non-educational", "conditional", [(1470, 800), (2520, 800)]),
        Edge("l-retrieve-strategy", "retrieve", "strategy", "strategy select"),
        Edge("l-strategy-direct", "strategy", "direct", "simple"),
        Edge("l-strategy-multi", "strategy", "multi", "medium"),
        Edge("l-strategy-decomp", "strategy", "decomp", "complex"),
        Edge("l-multi-expand", "multi", "expand_llm", "variants", "llm"),
        Edge("l-decomp-expand", "decomp", "expand_llm", "subqueries", "llm"),
        Edge("l-direct-hybrid", "direct", "hybrid", "query"),
        Edge("l-multi-hybrid", "multi", "hybrid", "fused candidates"),
        Edge("l-decomp-hybrid", "decomp", "hybrid", "per-subquery results"),
        Edge("l-expand-hybrid", "expand_llm", "hybrid", "augmented queries", "llm"),
        Edge("l-hybrid-milvus", "hybrid", "milvus", "dense"),
        Edge("l-hybrid-bm25", "hybrid", "bm25", "sparse"),
        Edge("l-milvus-candidates", "milvus", "candidates", "scores", "data"),
        Edge("l-bm25-candidates", "bm25", "candidates", "ranks", "data"),
        Edge("l-candidates-rerank", "candidates", "rerank", "RRF candidates", "data", [(1600, 1045), (1600, 380)]),
        Edge("l-rerank-cross", "rerank", "crossencoder", "score pairs"),
        Edge("l-rerank-gate", "rerank", "gate", "rerank_score", "data"),
        Edge("l-gate-generate", "gate", "generate", "accept"),
        Edge("l-gate-retry", "gate", "retry", "retry", "retry"),
        Edge("l-gate-abstain", "gate", "abstain", "abstain", "conditional"),
        Edge("l-retry-retrieve", "retry", "retrieve", "new retrieval plan", "retry", [(1590, 870), (1590, 210), (1155, 210)]),
        Edge("l-generate-normal", "generate", "normal_llm", "normal path"),
        Edge("l-generate-complex", "generate", "complex", "complex path"),
        Edge("l-normal-sse", "normal_llm", "sse_out", "tokens / full answer", "llm"),
        Edge("l-complex-sub", "complex", "sub_llm", "group contexts"),
        Edge("l-sub-synth", "sub_llm", "synth_llm", "sub answers", "llm"),
        Edge("l-synth-sse", "synth_llm", "sse_out", "full synthesis", "llm", [(2580, 935), (2580, 365)]),
        Edge("l-chitchat-sse", "chitchat", "sse_out", "stream", "llm", [(2570, 1220), (2570, 370)]),
        Edge("l-normal-finalize", "normal_llm", "finalize", "answer"),
        Edge("l-synth-finalize", "synth_llm", "finalize", "answer"),
        Edge("l-chitchat-finalize", "chitchat", "finalize", "answer"),
        Edge("l-abstain-finalize", "abstain", "finalize", "abstain answer", "conditional"),
        Edge("l-finalize-end", "finalize", "end", "END"),
        Edge("l-finalize-memory", "finalize", "memory_out", "updated history", "state", [(2600, 1075), (2600, 810)]),
        Edge("l-sse-response", "sse_out", "response", "stream complete", "async"),
        Edge("l-response-mysql", "response", "mysql_out", "persist", "data"),
        Edge("l-response-ui", "response", "sse", "done payload", "async", [(2860, 515), (440, 515)]),
        Edge("l-service-checkpoint", "service", "checkpoint", "session thread", "state"),
    ]
    return Page(
        "langgraph",
        "teachAgent · LangGraph 状态机与 LLM 调用",
        "紫色节点为 ChatOpenAI 调用；绿色为数据存储；橙色虚线为条件与纠正路径",
        3000,
        1660,
        groups,
        nodes,
        edges,
    )


def main() -> int:
    pages = [overview_page(), langgraph_page()]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for page in pages:
        svg_path = OUTPUT_DIR / f"teachAgent-{page.id}-flow.svg"
        svg_path.write_text(render_svg(page), encoding="utf-8")
        print(svg_path)
    drawio_path = OUTPUT_DIR / "teachAgent-project-flow.drawio"
    drawio_path.write_text(render_drawio(pages), encoding="utf-8")
    print(drawio_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
