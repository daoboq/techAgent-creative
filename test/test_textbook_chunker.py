"""Tests for structure-aware textbook chunking."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from langchain_core.documents import Document


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ingestion.chunker import split_documents
from ingestion.textbook_chunker import (
    extract_textbook_outline,
    split_textbook_documents,
)


def _page(text: str, page: int) -> Document:
    return Document(
        page_content=text,
        metadata={
            "page": page,
            "source_file": "五年级数学.pdf",
            "file_type": "pdf",
        },
    )


class TextbookChunkerTests(unittest.TestCase):
    def test_detects_chapter_section_and_separates_content_types(self):
        docs = [
            _page(
                "5 简易方程\n"
                "1 用字母表示数\n"
                "小红比爸爸小30岁，可以用a+30表示爸爸的年龄。",
                57,
            ),
            _page(
                "方程的意义\n"
                "像100+x=250，3x=2.4这样，根据等量关系列出的含有未知数的等式是方程。\n"
                "你能自己写出一些方程吗？\n"
                "做一做\n"
                "下面哪些式子是方程？\n"
                "你知道吗\n"
                "早在三千六百多年前，埃及人就会用方程解决数学问题。\n"
                "63",
                68,
            ),
        ]

        chunks = split_textbook_documents(docs)

        self.assertEqual(
            [chunk.metadata["chunk_type"] for chunk in chunks],
            ["text", "concept", "exercise", "note"],
        )
        self.assertTrue(all(chunk.metadata["page"] in {57, 68} for chunk in chunks))
        self.assertEqual(chunks[0].metadata["chapter"], "5 简易方程")
        self.assertEqual(chunks[0].metadata["knowledge_point"], "1 用字母表示数")
        self.assertEqual(chunks[1].metadata["chapter"], "5 简易方程")
        self.assertEqual(chunks[1].metadata["knowledge_point"], "方程的意义")
        self.assertIn("【5 简易方程｜方程的意义｜概念】", chunks[1].page_content)
        self.assertIn("含有未知数的等式是方程", chunks[1].page_content)
        self.assertNotIn("做一做", chunks[1].page_content)
        self.assertIn("做一做", chunks[2].page_content)
        self.assertIn("早在三千六百多年前", chunks[3].page_content)
        self.assertNotIn("做一做", chunks[3].page_content)
        self.assertNotIn("\n63", chunks[-1].page_content)

    def test_explicit_chapter_is_preserved(self):
        chunks = split_textbook_documents(
            [_page("5 简易方程\n方程的意义\n含有未知数的等式是方程。", 68)],
            chapter="自定义第五章",
        )

        self.assertTrue(chunks)
        self.assertEqual(chunks[0].metadata["chapter"], "自定义第五章")
        self.assertEqual(chunks[0].metadata["knowledge_point"], "方程的意义")

    def test_outline_from_toc_supports_unseen_chapter_names(self):
        docs = [
            _page("目录\n1 数的认识\n2 图形与几何\n3 统计与概率", 3),
            _page("2 图形与几何\n认识长方形和正方形。\n周长是图形一周的长度。", 20),
        ]

        outline = extract_textbook_outline(docs)
        chunks = split_textbook_documents(docs[1:], outline=outline)

        self.assertEqual(
            outline,
            {1: "数的认识", 2: "图形与几何", 3: "统计与概率"},
        )
        self.assertTrue(chunks)
        self.assertEqual(chunks[0].metadata["chapter"], "2 图形与几何")
        self.assertIn("【2 图形与几何", chunks[0].page_content)

    def test_long_structural_block_respects_total_chunk_limit(self):
        long_text = "这是教材正文。" * 120
        chunks = split_textbook_documents(
            [_page(f"方程的意义\n{long_text}", 68)],
            max_chars=220,
            overlap=30,
        )

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk.page_content) <= 220 for chunk in chunks))
        self.assertTrue(
            all(chunk.metadata["knowledge_point"] == "方程的意义" for chunk in chunks)
        )

    def test_split_documents_dispatches_textbook_strategy(self):
        chunks = split_documents(
            [_page("方程的意义\n含有未知数的等式是方程。", 68)],
            subject="数学",
            grade="五年级",
            strategy="textbook",
            doc_id="document-record-1",
        )

        self.assertTrue(chunks)
        self.assertEqual(chunks[0]["doc_id"], "document-record-1")
        self.assertEqual(chunks[0]["chunk_type"], "concept")
        self.assertEqual(chunks[0]["knowledge_point"], "方程的意义")
        self.assertEqual(chunks[0]["subject"], "数学")
        self.assertEqual(chunks[0]["grade"], "五年级")


if __name__ == "__main__":
    unittest.main(verbosity=2)
