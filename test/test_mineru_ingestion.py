"""Tests for MinerU structured-output chunking."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.mineru import split_mineru_file
from ingestion.pipeline import IngestionPipeline


class MinerUIngestionTests(unittest.TestCase):
    def test_stem_parser_builds_chapter_tree_roles_and_evidence_bundles(self):
        def text(value: str) -> list[dict]:
            return [{"type": "text", "content": value}]

        chapters = [
            "1 小数乘法 2",
            "2 位置 19",
            "3 小数除法 24",
            "4 可能性 44",
            "5 简易方程 52",
            "6 多边形的面积 84",
            "7 数学广角——植树问题 104",
            "8 总复习 109",
        ]
        middle_json = {
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {"type": "doc_title", "level": 1, "content": text("编者的话")},
                        {"type": "text", "content": text("亲爱的同学，新的学期开始了。")},
                    ],
                },
                {
                    "page_idx": 1,
                    "blocks": [
                        {
                            "type": "text",
                            "content": text("版权所有 ISBN 责任编辑 出版 人民教育出版社 印次 开本 定价"),
                        }
                    ],
                },
                {
                    "page_idx": 2,
                    "blocks": [
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("目录"),
                        },
                        {
                            "type": "index",
                            "content": [
                                {
                                    "type": "text",
                                    "content": [{"type": "text", "content": item}],
                                }
                                for item in chapters[:5]
                            ],
                        },
                    ],
                },
                {
                    "page_idx": 3,
                    "blocks": [
                        {
                            "type": "index",
                            "content": [
                                {
                                    "type": "text",
                                    "content": [{"type": "text", "content": item}],
                                }
                                for item in chapters[5:]
                            ],
                        }
                    ],
                },
                {
                    "page_idx": 4,
                    "blocks": [
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("1 小数乘法"),
                        },
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("小数乘整数"),
                        },
                        {
                            "type": "text",
                            "content": text("买3个0.72元的物品，需要多少钱？"),
                        },
                        {
                            "type": "interline_equation",
                            "content": r"\begin{array}{c} 0. 7 2 \\ \times \quad 5 \\ \hline 3. 6 0 \end{array}",
                        },
                        {
                            "type": "text",
                            "content": text("小数乘整数的计算方法是先按整数乘法计算，再点上小数点。"),
                        },
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("做一做"),
                        },
                        {
                            "type": "text",
                            "content": text("列竖式计算。0.86×7"),
                        },
                    ],
                },
                {
                    "page_idx": 5,
                    "blocks": [
                        {
                            "type": "text",
                            "continues_prev": True,
                            "content": text("积的小数位数不够时，要在前面用0补足。"),
                        },
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("小数乘小数"),
                        },
                        {
                            "type": "text",
                            "content": text("小数乘小数先按整数乘法计算，再确定小数点位置。"),
                        },
                        {
                            "type": "table",
                            "table_caption": ["因数与积"],
                            "table_body": (
                                "<table><tr><th>因数</th><th>因数</th><th>积</th></tr>"
                                "<tr><td>3.2</td><td>1.5</td><td></td></tr></table>"
                            ),
                        },
                        {
                            "type": "chart",
                            "content": [
                                {"type": "text", "content": "图1 小数乘法示意图"}
                            ],
                            "img_path": "images/decimal_chart.jpg",
                        },
                    ],
                },
                {
                    "page_idx": 6,
                    "blocks": [
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("练习九"),
                        },
                        {
                            "type": "text",
                            "content": text("计算下面各题。"),
                        },
                    ],
                },
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "math_middle.json"
            path.write_text(json.dumps(middle_json, ensure_ascii=False), encoding="utf-8")
            chunks = split_mineru_file(
                str(path),
                subject="数学",
                grade="五年级",
                doc_id="doc-math",
            )

        outlines = [c for c in chunks if c["chunk_type"] == "outline"]
        book = next(c for c in outlines if c["node_type"] == "book_outline")
        chapter_outlines = [c for c in outlines if c["node_type"] == "chapter_outline"]
        self.assertEqual(len(chapter_outlines), 8)
        self.assertIn("8 总复习", book["text"])
        first_outline = next(c for c in chapter_outlines if c["chapter"] == "1 小数乘法")
        self.assertIn("小数乘整数", first_outline["text"])
        self.assertIn("小数乘小数", first_outline["text"])

        self.assertTrue(all(c.get("textbook_profile") == "stem" for c in chunks))
        self.assertFalse(any("版权所有" in c["text"] for c in chunks))
        chapter_one = [
            c
            for c in chunks
            if c["chunk_type"] != "outline" and c["chapter"] == "1 小数乘法"
        ]
        self.assertTrue(chapter_one)
        self.assertFalse(any(c["chapter"] == "编者的话" for c in chunks))
        self.assertFalse(any(c["chapter"] == "练习九" for c in chunks))

        formula = next(c for c in chapter_one if c["chunk_type"] == "equation")
        question = next(c for c in chapter_one if "买3个" in c["text"])
        rule = next(c for c in chapter_one if "计算方法是先按整数乘法" in c["text"])
        self.assertEqual(formula["role"], "formula")
        self.assertEqual(rule["role"], "rule")
        self.assertEqual(formula["bundle_id"], question["bundle_id"])
        self.assertEqual(formula["bundle_id"], rule["bundle_id"])
        self.assertIn(r"0. 7 2", formula["text"])
        self.assertIn("0.72×5", formula["search_text"])
        self.assertIn("3.60", formula["search_text"])
        self.assertEqual(formula["parse_status"], "normalized")

        continuation = next(c for c in chapter_one if "积的小数位数不够" in c["text"])
        self.assertIn("列竖式计算", continuation["text"])
        self.assertEqual(continuation["knowledge_point"], "做一做")
        self.assertEqual(continuation["role"], "exercise")

        table = next(c for c in chapter_one if c["chunk_type"] == "table")
        self.assertEqual(table["role"], "table")
        self.assertIn("因数\t因数\t积", table["text"])
        self.assertIn("<table>", table["raw_content"])

        visual = next(c for c in chapter_one if c["chunk_type"] == "chart")
        self.assertEqual(visual["role"], "visual")
        self.assertEqual(visual["visual_status"], "caption_only")
        self.assertEqual(visual["visual_description"], "")
        self.assertIn("images/decimal_chart.jpg", visual["text"])

        exercise = next(c for c in chapter_one if c["knowledge_point"] == "练习九")
        self.assertEqual(exercise["role"], "exercise")
        self.assertEqual(exercise["chapter"], "1 小数乘法")

    def test_physics_fixture_preserves_formula_conditions_and_visual_status(self):
        def text(value: str) -> list[dict]:
            return [{"type": "text", "content": value}]

        middle_json = {
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {"type": "paragraph_title", "level": 2, "content": text("目录")},
                        {
                            "type": "index",
                            "content": [
                                {
                                    "type": "text",
                                    "content": [
                                        {"type": "text", "content": "第十章 浮力 1"},
                                        {
                                            "type": "text",
                                            "content": "  第1节 浮力 1",
                                        },
                                        {
                                            "type": "text",
                                            "content": "  第2节 阿基米德原理 5",
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                },
                {
                    "page_idx": 1,
                    "blocks": [
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("第十章 浮力"),
                        },
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("第2节 阿基米德原理"),
                        },
                        {
                            "type": "text",
                            "content": text(
                                "阿基米德原理：浸在液体中的物体受到向上的浮力，"
                                "浮力的大小等于物体排开的液体所受的重力。"
                            ),
                        },
                        {
                            "type": "interline_equation",
                            "content": r"F_{浮}=\rho_{液}gV_{排}",
                        },
                        {
                            "type": "text",
                            "content": text(
                                "适用条件：物体全部或部分浸入液体，V排表示物体排开液体的体积。"
                            ),
                        },
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text("实验：探究浮力大小"),
                        },
                        {"type": "text", "content": text("实验步骤：测出物体重力，再测拉力。")},
                        {
                            "type": "image",
                            "content": [{"type": "text", "content": "图10.2-1"}],
                            "img_path": "images/physics_force.jpg",
                        },
                    ],
                },
            ]
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "physics_middle.json"
            path.write_text(json.dumps(middle_json, ensure_ascii=False), encoding="utf-8")
            chunks = split_mineru_file(
                str(path),
                subject="物理",
                grade="八年级",
                doc_id="doc-physics",
            )

        body = [c for c in chunks if c["chunk_type"] != "outline"]
        formula = next(c for c in body if c["chunk_type"] == "equation")
        principle = next(c for c in body if "阿基米德原理" in c["text"])
        condition = next(c for c in body if "适用条件" in c["text"])
        experiment = next(c for c in body if "实验步骤" in c["text"])
        visual = next(c for c in body if c["chunk_type"] == "image")

        self.assertEqual(formula["chapter"], "第十章 浮力")
        self.assertEqual(formula["knowledge_point"], "第2节 阿基米德原理")
        self.assertEqual(formula["bundle_id"], principle["bundle_id"])
        self.assertEqual(formula["bundle_id"], condition["bundle_id"])
        self.assertEqual(experiment["role"], "experiment")
        self.assertNotEqual(experiment["bundle_id"], formula["bundle_id"])
        self.assertEqual(visual["visual_status"], "caption_only")
        self.assertEqual(visual["visual_description"], "")
        self.assertIn("F_浮", formula["search_text"])

    def test_mineru_builds_canonical_unit_outline_and_preserves_article_hierarchy(self):
        def text_block(value: str) -> list[dict]:
            return [{"type": "text", "content": value}]

        middle_json = {
            "schema": "docvortex.middle",
            "schema_version": "2.0",
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {
                            "type": "doc_title",
                            "level": 1,
                            "content": text_block("网络搜索技巧"),
                        },
                        {"type": "text", "content": text_block("上一节正文。")},
                    ],
                },
                {
                    "page_idx": 1,
                    "blocks": [
                        {"type": "text", "content": text_block("目录")},
                        {
                            "type": "text",
                            "content": text_block("第五单元 阅读 18 中国石拱桥/茅以昇 98"),
                        },
                        {
                            "type": "text",
                            "content": text_block("19 苏州园林/叶圣陶 104"),
                        },
                        {
                            "type": "text",
                            "content": text_block("20*人民英雄永垂不朽"),
                        },
                        {
                            "type": "text",
                            "content": text_block("——瞻仰首都人民英雄纪念碑/周定舫 108"),
                        },
                        {
                            "type": "text",
                            "content": text_block("21*蝉/法布尔 116"),
                        },
                        {
                            "type": "text",
                            "content": text_block("22*梦回繁华/毛宁 122"),
                        },
                        {
                            "type": "text",
                            "content": text_block("写作 说明事物要抓住特征 126"),
                        },
                        {"type": "text", "content": text_block("口语交际")},
                        {"type": "text", "content": text_block("复述与转述 129")},
                        {"type": "text", "content": text_block("名著导读")},
                        {
                            "type": "text",
                            "content": text_block("《昆虫记》科普作品的阅读 131"),
                        },
                        {
                            "type": "text",
                            "content": text_block("第六单元 阅读 23 《孟子》三章 136"),
                        },
                    ],
                },
                {
                    "page_idx": 2,
                    "blocks": [
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text_block("第五单元"),
                        },
                        {
                            "type": "text",
                            "content": text_block("阅读介绍中国建筑、园林、绘画艺术的文章。"),
                        },
                    ],
                },
                {
                    "page_idx": 3,
                    "blocks": [
                        {"type": "header", "content": text_block("#")},
                        {
                            "type": "doc_title",
                            "level": 1,
                            "content": text_block("21 蝉"),
                        },
                        {
                            "type": "doc_title",
                            "level": 1,
                            "content": text_block("法布尔"),
                        },
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text_block("蝉的地穴"),
                        },
                        {
                            "type": "text",
                            "content": text_block("我有研究蝉的习性的很好环境。"),
                        },
                        {"type": "footer", "content": text_block("阅读")},
                        {"type": "footer", "content": text_block("第五单元")},
                    ],
                },
                {
                    "page_idx": 4,
                    "blocks": [
                        {
                            "type": "paragraph_title",
                            "level": 2,
                            "content": text_block("蝉的卵"),
                        },
                        {
                            "type": "text",
                            "content": text_block("普通的蝉喜欢在干的细枝上产卵。"),
                        },
                        {"type": "footer", "content": text_block("阅读")},
                        {"type": "footer", "content": text_block("第五单元")},
                    ],
                },
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "middle_json.json"
            path.write_text(json.dumps(middle_json, ensure_ascii=False), encoding="utf-8")
            chunks = split_mineru_file(
                str(path),
                subject="语文",
                grade="八年级",
                doc_id="doc-chinese",
            )

        outlines = [chunk for chunk in chunks if chunk["chunk_type"] == "outline"]
        self.assertEqual(len(outlines), 1)
        outline = outlines[0]
        self.assertEqual(outline["chapter"], "第五单元")
        self.assertEqual(outline["knowledge_point"], "单元目录")
        self.assertIn("阅读课文", outline["text"])
        self.assertIn("18 中国石拱桥 / 茅以昇", outline["text"])
        self.assertIn("19 苏州园林 / 叶圣陶", outline["text"])
        self.assertIn(
            "20 人民英雄永垂不朽——瞻仰首都人民英雄纪念碑 / 周定舫",
            outline["text"],
        )
        self.assertIn("21 蝉 / 法布尔", outline["text"])
        self.assertIn("22 梦回繁华 / 毛宁", outline["text"])
        self.assertNotIn("第六单元", outline["text"])

        intro = next(chunk for chunk in chunks if "阅读介绍中国建筑" in chunk["text"])
        self.assertEqual(intro["chapter"], "第五单元")
        self.assertNotEqual(intro["chapter"], "网络搜索技巧")

        article_chunks = [
            chunk
            for chunk in chunks
            if chunk["page"] in {4, 5} and chunk["chunk_type"] == "text"
        ]
        self.assertTrue(article_chunks)
        self.assertTrue(all(chunk["chapter"] == "21 蝉" for chunk in article_chunks))
        self.assertTrue(all(chunk["unit"] == "第五单元" for chunk in article_chunks))
        self.assertTrue(
            all(chunk["chapter"] != "法布尔" for chunk in chunks)
        )
        by_section = {chunk["knowledge_point"]: chunk for chunk in article_chunks}
        self.assertIn("蝉的地穴", by_section)
        self.assertIn("蝉的卵", by_section)
        for chunk in article_chunks:
            self.assertNotIn("\n阅读\n第五单元", chunk["text"])
            self.assertFalse(chunk["text"].rstrip().endswith("第五单元"))

    def test_content_list_preserves_heading_hierarchy_and_block_types(self):
        content_list = [
            {
                "type": "text",
                "text": "五年级数学",
                "text_level": 1,
                "page_idx": 0,
            },
            {
                "type": "text",
                "text": "第一单元 数与运算",
                "text_level": 2,
                "page_idx": 0,
            },
            {
                "type": "text",
                "text": "小数乘法可以先按整数乘法计算，再确定小数点位置。",
                "page_idx": 0,
            },
            {
                "type": "table",
                "table_caption": ["商品价格"],
                "table_body": "<table><tr><th>商品</th><th>价格</th></tr>"
                "<tr><td>铅笔</td><td>2.5</td></tr></table>",
                "page_idx": 1,
            },
            {
                "type": "text",
                "text": "方程的意义",
                "text_level": 2,
                "page_idx": 1,
            },
            {
                "type": "equation",
                "text": "100+x=250",
                "text_format": "latex",
                "page_idx": 1,
            },
            {
                "type": "image",
                "image_caption": ["天平示意图"],
                "img_path": "images/balance.jpg",
                "page_idx": 2,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "content_list.json"
            path.write_text(
                json.dumps(content_list, ensure_ascii=False),
                encoding="utf-8",
            )
            chunks = split_mineru_file(
                str(path),
                subject="数学",
                grade="五年级",
                doc_id="doc-1",
            )

        self.assertEqual(
            [chunk["chunk_type"] for chunk in chunks],
            ["text", "table", "equation", "image"],
        )
        self.assertEqual(chunks[0]["chapter"], "五年级数学")
        self.assertEqual(chunks[0]["knowledge_point"], "第一单元 数与运算")
        self.assertEqual(
            chunks[0]["section_path"],
            "五年级数学 > 第一单元 数与运算",
        )
        self.assertEqual(chunks[1]["page"], 2)
        self.assertIn("商品价格", chunks[1]["text"])
        self.assertIn("铅笔", chunks[1]["text"])
        self.assertEqual(chunks[2]["knowledge_point"], "方程的意义")
        self.assertIn("100+x=250", chunks[2]["text"])
        self.assertIn("images/balance.jpg", chunks[3]["text"])
        self.assertTrue(all(chunk["doc_id"] == "doc-1" for chunk in chunks))

    def test_markdown_headings_and_page_markers_are_preserved(self):
        markdown = """<!-- page_idx: 4 -->
# 第一章 数与代数
## 1.1 小数乘法

小数乘法保留标题层级和原始页码。
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "textbook.md"
            path.write_text(markdown, encoding="utf-8")
            chunks = split_mineru_file(
                str(path),
                subject="数学",
                grade="五年级",
            )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page"], 5)
        self.assertEqual(chunks[0]["chapter"], "第一章 数与代数")
        self.assertEqual(chunks[0]["knowledge_point"], "1.1 小数乘法")
        self.assertIn("【第一章 数与代数｜1.1 小数乘法】", chunks[0]["text"])

    def test_pipeline_routes_mineru_strategy_without_generic_cleaner(self):
        content_list = [
            {"type": "text", "text": "第一章 数与运算", "text_level": 1},
            {"type": "text", "text": "这里保留 Markdown 与结构化正文。"},
        ]

        class FakeVectorStore:
            def __init__(self):
                self.chunks = []

            def insert_chunks(self, chunks):
                self.chunks.extend(chunks)
                return [index for index, _ in enumerate(chunks, start=1)]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "content_list.json"
            path.write_text(
                json.dumps(content_list, ensure_ascii=False),
                encoding="utf-8",
            )
            vector_store = FakeVectorStore()
            result = IngestionPipeline(vector_store).process_file(
                str(path),
                subject="数学",
                grade="五年级",
                strategy="mineru",
                doc_id="doc-mineru",
            )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["chunk_count"], 1)
        self.assertEqual(vector_store.chunks[0]["doc_id"], "doc-mineru")
        self.assertEqual(vector_store.chunks[0]["chapter"], "第一章 数与运算")

    def test_mineru_4_middle_json_shape_is_supported(self):
        middle_json = {
            "schema": "docvortex.middle",
            "schema_version": "2.0",
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {
                            "type": "title",
                            "level": 1,
                            "content": [
                                {
                                    "type": "text",
                                    "content": "第一章 数与代数",
                                }
                            ],
                        },
                        {
                            "type": "text",
                            "content": [
                                {"type": "text", "content": "数的认识。"},
                                {"type": "text", "content": "分数与小数。"},
                            ],
                        },
                    ],
                }
            ],
        }

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "middle_json.json"
            path.write_text(
                json.dumps(middle_json, ensure_ascii=False),
                encoding="utf-8",
            )
            chunks = split_mineru_file(str(path), subject="数学", grade="五年级")

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["page"], 1)
        self.assertEqual(chunks[0]["chapter"], "第一章 数与代数")
        self.assertIn("数的认识", chunks[0]["text"])
        self.assertIn("分数与小数", chunks[0]["text"])

    def test_pipeline_auto_converts_pdf_before_ingestion(self):
        middle_json = {
            "pages": [
                {
                    "page_idx": 0,
                    "blocks": [
                        {
                            "type": "title",
                            "level": 1,
                            "content": [{"type": "text", "content": "第一章 数与运算"}],
                        },
                        {
                            "type": "text",
                            "content": [{"type": "text", "content": "教材正文。"}],
                        },
                    ],
                }
            ]
        }

        class FakeVectorStore:
            def __init__(self):
                self.chunks = []

            def insert_chunks(self, chunks):
                self.chunks.extend(chunks)
                return list(range(len(chunks)))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf_path = root / "textbook.pdf"
            pdf_path.write_bytes(b"%PDF-placeholder")
            structured_path = root / "middle_json.json"
            structured_path.write_text(
                json.dumps(middle_json, ensure_ascii=False),
                encoding="utf-8",
            )
            conversion = {
                "output_dir": str(root),
                "archive_path": str(root / "textbook.zip"),
                "middle_json_path": str(structured_path),
                "markdown_path": str(root / "markdown.md"),
                "structured_content_path": "",
            }
            vector_store = FakeVectorStore()
            with patch(
                "ingestion.pipeline.MineruConverter.convert_pdf",
                return_value=conversion,
            ) as convert:
                result = IngestionPipeline(vector_store).process_file(
                    str(pdf_path),
                    subject="数学",
                    grade="五年级",
                    strategy="mineru",
                    doc_id="doc-pdf",
                )

        self.assertEqual(result["status"], "success")
        self.assertEqual(result["mineru"], conversion)
        convert.assert_called_once()
        self.assertEqual(vector_store.chunks[0]["source_file"], "textbook.pdf")
        self.assertEqual(vector_store.chunks[0]["file_type"], "pdf")


if __name__ == "__main__":
    unittest.main(verbosity=2)
