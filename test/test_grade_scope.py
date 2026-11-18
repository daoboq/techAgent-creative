"""Grade range, upload validation, and exact retrieval isolation tests."""

from __future__ import annotations

import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from pydantic import ValidationError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _SelectCollector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.selects: dict[str, dict] = {}
        self._current_select = ""
        self._option: dict | None = None

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "select" and attributes.get("id"):
            self._current_select = attributes["id"]
            self.selects[self._current_select] = {
                "attrs": attributes,
                "options": [],
            }
        elif tag == "option" and self._current_select:
            self._option = {"attrs": attributes, "text": ""}

    def handle_data(self, data):
        if self._option is not None:
            self._option["text"] += data

    def handle_endtag(self, tag):
        if tag == "option" and self._option is not None:
            option = self._option
            option["text"] = option["text"].strip()
            self.selects[self._current_select]["options"].append(option)
            self._option = None
        elif tag == "select":
            self._current_select = ""


class GradeUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from models.grades import GRADE_OPTIONS

        parser = _SelectCollector()
        parser.feed((PROJECT_ROOT / "static" / "index.html").read_text(encoding="utf-8"))
        cls.grades = GRADE_OPTIONS
        cls.parser = parser

    def test_upload_select_requires_all_twelve_grades(self):
        upload = self.parser.selects["document-grade"]
        self.assertIn("required", upload["attrs"])
        self.assertEqual(upload["options"][0]["text"], "请选择年级")
        self.assertEqual(
            [option["text"] for option in upload["options"][1:]],
            list(self.grades),
        )

    def test_qa_select_keeps_all_and_adds_all_twelve_grades(self):
        qa = self.parser.selects["qa-grade"]
        self.assertEqual(qa["options"][0]["text"], "全部")
        self.assertEqual(
            [option["text"] for option in qa["options"][1:]],
            list(self.grades),
        )


class GradeSchemaTests(unittest.TestCase):
    def test_ask_grade_is_optional_but_rejects_unknown_values(self):
        from models.schemas import AskRequest

        self.assertIsNone(AskRequest(query="问题", grade="").grade)
        self.assertEqual(AskRequest(query="问题", grade=" 十年级 ").grade, "十年级")
        with self.assertRaises(ValidationError):
            AskRequest(query="问题", grade="十三年级")

    def test_sql_import_requires_a_supported_grade(self):
        from models.schemas import SQLImportRequest

        with self.assertRaises(ValidationError):
            SQLImportRequest(db_url="sqlite:///demo", table_name="items", subject="数学")
        with self.assertRaises(ValidationError):
            SQLImportRequest(
                db_url="sqlite:///demo",
                table_name="items",
                subject="数学",
                grade="高中",
            )
        request = SQLImportRequest(
            db_url="sqlite:///demo",
            table_name="items",
            subject="数学",
            grade="十二年级",
        )
        self.assertEqual(request.grade, "十二年级")


class UploadGradeValidationTests(unittest.TestCase):
    def setUp(self):
        from main import AppState, create_app

        class FakeDocumentService:
            def __init__(self):
                self.calls = []

            async def upload_and_process(self, **kwargs):
                self.calls.append(kwargs)
                return {
                    "status": "success",
                    "chunk_count": 1,
                    "doc_id": "doc-1",
                }

        self.service = FakeDocumentService()
        app = create_app(
            app_state=AppState(
                vector_store=object(),
                rag_graph=object(),
                rag_service=object(),
                document_service=self.service,
            ),
            initialize_runtime=False,
        )
        self.client_context = TestClient(app)
        self.client = self.client_context.__enter__()

    def tearDown(self):
        self.client_context.__exit__(None, None, None)

    def _upload(self, grade: str | None):
        data = {"subject": "数学", "strategy": "recursive"}
        if grade is not None:
            data["grade"] = grade
        return self.client.post(
            "/api/v1/documents/upload",
            data=data,
            files={"file": ("textbook.txt", b"grade test", "text/plain")},
        )

    def test_upload_rejects_missing_and_unknown_grades_before_processing(self):
        for grade in (None, "", "   ", "十三年级"):
            response = self._upload(grade)
            self.assertEqual(400, response.status_code)
        self.assertEqual([], self.service.calls)

    def test_upload_accepts_high_school_grades(self):
        for grade in ("十年级", "十一年级", "十二年级"):
            response = self._upload(grade)
            self.assertEqual(200, response.status_code)

        self.assertEqual(
            ["十年级", "十一年级", "十二年级"],
            [call["grade"] for call in self.service.calls],
        )


class ExactGradeRetrievalTests(unittest.TestCase):
    def setUp(self):
        from core.vectorestore import K12VectorStore

        class FakeBM25:
            def get_scores(self, tokens):
                return np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        self.store = object.__new__(K12VectorStore)
        self.store.bm25 = FakeBM25()
        self.store.bm25_docs = [
            {"id": 1, "chunk_text": "九年级", "subject": "数学", "grade": "九年级"},
            {"id": 2, "chunk_text": "十年级", "subject": "数学", "grade": "十年级"},
            {"id": 3, "chunk_text": "十一年级", "subject": "数学", "grade": "十一年级"},
            {"id": 4, "chunk_text": "十二年级", "subject": "数学", "grade": "十二年级"},
            {"id": 5, "chunk_text": "未标年级", "subject": "数学", "grade": ""},
        ]

    def test_sparse_search_uses_exact_grade_and_subject_filters(self):
        results = self.store._sparse_search("教材", "数学", "十年级", 10)

        self.assertEqual(["十年级"], [doc["grade"] for doc in results])
        self.assertEqual([], self.store._sparse_search("教材", "物理", None, 10))

    def test_sparse_search_without_grade_keeps_all_legacy_documents(self):
        results = self.store._sparse_search("教材", "数学", None, 10)

        self.assertIn("", {doc["grade"] for doc in results})
        self.assertGreaterEqual(len(results), 5)

    def test_dense_filter_uses_exact_equality(self):
        expression = self.store._build_filter_expression("数学", "十二年级")

        self.assertEqual("subject == '数学' and grade == '十二年级'", expression)


if __name__ == "__main__":
    unittest.main(verbosity=2)
