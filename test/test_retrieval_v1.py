"""Focused tests for the RAG retrieval quality V1 behavior."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class RetrievalGateTests(unittest.TestCase):
    def test_accepts_when_top1_and_relevant_count_pass_thresholds(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "doc_id": "a", "rerank_score": 0.60}],
            retry_count=0,
            max_retries=2,
            reranker_available=True,
        )

        self.assertEqual(decision["action"], "accept")
        self.assertEqual(decision["metrics"]["relevant_count"], 1)

    def test_retries_empty_candidates_then_abstains_after_limit(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        retry = evaluate_retrieval_gate([], retry_count=0, max_retries=2)
        abstain = evaluate_retrieval_gate([], retry_count=2, max_retries=2)

        self.assertEqual(retry["action"], "retry")
        self.assertEqual(retry["suggested_strategy"], "hyde")
        self.assertEqual(abstain["action"], "abstain")

    def test_enforce_mode_abstains_when_reranker_is_unavailable(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "score": 1.0}],
            reranker_available=False,
            gate_mode="enforce",
        )

        self.assertEqual(decision["action"], "abstain")
        self.assertIn("reranker_unavailable", decision["reason_codes"])

    def test_observe_mode_records_unavailable_reranker_but_allows_generation(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "score": 1.0}],
            reranker_available=False,
            gate_mode="observe",
        )

        self.assertEqual(decision["action"], "accept")
        self.assertIn("would_abstain", decision["reason_codes"])

    def test_low_top1_uses_step_back_after_first_retry(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [{"id": 1, "rerank_score": 0.59}],
            retry_count=1,
            max_retries=2,
            reranker_available=True,
        )

        self.assertEqual(decision["action"], "retry")
        self.assertEqual(decision["suggested_strategy"], "step_back")

    def test_catalog_query_rejects_high_scoring_noise_without_outline(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [
                {
                    "id": 1,
                    "doc_id": "doc",
                    "rerank_score": 0.99,
                    "chunk_type": "text",
                    "text": "写作\n第五单元",
                }
            ],
            retry_count=0,
            max_retries=2,
            reranker_available=True,
            evidence_requirement="unit_outline",
        )

        self.assertEqual(decision["action"], "abstain")
        self.assertIn("required_outline_missing", decision["reason_codes"])

    def test_catalog_query_accepts_when_outline_is_relevant(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [
                {
                    "id": 2,
                    "doc_id": "doc",
                    "rerank_score": 0.82,
                    "chunk_type": "outline",
                    "text": "【第五单元｜单元目录】",
                },
                {
                    "id": 1,
                    "doc_id": "doc",
                    "rerank_score": 0.95,
                    "chunk_type": "text",
                    "text": "第五单元",
                },
            ],
            retry_count=0,
            max_retries=2,
            reranker_available=True,
            evidence_requirement="unit_outline",
        )

        self.assertEqual(decision["action"], "accept")

    def test_formula_query_requires_condition_or_source_context(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        missing = evaluate_retrieval_gate(
            [
                {
                    "id": 1,
                    "doc_id": "doc",
                    "rerank_score": 0.95,
                    "chunk_type": "equation",
                    "role": "formula",
                    "bundle_id": "b1",
                    "text": "公式：F浮=ρ液gV排",
                }
            ],
            reranker_available=True,
            evidence_requirement="formula_with_conditions",
        )
        complete = evaluate_retrieval_gate(
            [
                {
                    "id": 1,
                    "doc_id": "doc",
                    "rerank_score": 0.95,
                    "chunk_type": "equation",
                    "role": "formula",
                    "bundle_id": "b1",
                    "text": "公式：F浮=ρ液gV排",
                },
                {
                    "id": 2,
                    "doc_id": "doc",
                    "rerank_score": 0.85,
                    "chunk_type": "text",
                    "role": "rule",
                    "bundle_id": "b1",
                    "text": "适用条件：物体全部或部分浸入液体。",
                },
            ],
            reranker_available=True,
            evidence_requirement="formula_with_conditions",
        )

        self.assertEqual(missing["action"], "abstain")
        self.assertIn("required_conditions_missing", missing["reason_codes"])
        self.assertEqual(complete["action"], "accept")

    def test_visual_query_does_not_accept_caption_only_as_description(self):
        from core.retrieval_quality import evaluate_retrieval_gate

        decision = evaluate_retrieval_gate(
            [
                {
                    "id": 1,
                    "doc_id": "doc",
                    "rerank_score": 0.95,
                    "chunk_type": "image",
                    "role": "visual",
                    "visual_status": "caption_only",
                    "visual_description": "",
                    "text": "图10.2-1 阿基米德原理实验",
                }
            ],
            reranker_available=True,
            evidence_requirement="visual_evidence",
        )

        self.assertEqual(decision["action"], "abstain")
        self.assertIn("required_visual_evidence_missing", decision["reason_codes"])


class RerankerTests(unittest.IsolatedAsyncioTestCase):
    async def test_cross_encoder_is_lazy_and_scores_are_sigmoid_normalized(self):
        from core.reranker import CrossEncoderReranker

        calls = []

        class FakeModel:
            def predict(self, pairs, **kwargs):
                calls.append((pairs, kwargs))
                return [0.0, math.log(3)]

        model_builds = []

        def build_model(*args, **kwargs):
            model_builds.append((args, kwargs))
            return FakeModel()

        reranker = CrossEncoderReranker(
            enabled=True,
            model_name="fake-model",
            batch_size=2,
            model_factory=build_model,
        )

        self.assertEqual(model_builds, [])
        ranked = await reranker.rerank(
            "query",
            [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}],
        )

        self.assertEqual(len(model_builds), 1)
        self.assertEqual(calls[0][0], [("query", "a"), ("query", "b")])
        self.assertEqual(calls[0][1]["activation_fn"](2.0), 2.0)
        self.assertAlmostEqual(ranked[0]["rerank_score"], 0.75, places=6)
        self.assertAlmostEqual(ranked[1]["rerank_score"], 0.5, places=6)
        self.assertEqual(ranked[0]["id"], 2)

    async def test_disabled_reranker_reports_unavailable(self):
        from core.reranker import CrossEncoderReranker, RerankerUnavailableError

        reranker = CrossEncoderReranker(enabled=False)

        with self.assertRaises(RerankerUnavailableError):
            await reranker.rerank("query", [{"id": 1, "text": "a"}])


class OutlineRetrievalTests(unittest.IsolatedAsyncioTestCase):
    def test_only_explicit_unit_catalog_questions_require_outline(self):
        from core.nodes.retriever import detect_evidence_requirement

        self.assertEqual(
            detect_evidence_requirement("第五单元有哪些文章，文章叫什么？"),
            "catalog_outline",
        )
        self.assertEqual(
            detect_evidence_requirement("第五单元《蝉》的卵有什么特点？"),
            "",
        )
        self.assertEqual(
            detect_evidence_requirement("《蝉的卵》为什么吸引人？"),
            "",
        )
        self.assertEqual(
            detect_evidence_requirement("小数乘法包括哪些小节？"),
            "catalog_outline",
        )
        self.assertEqual(
            detect_evidence_requirement("阿基米德原理的公式和适用条件是什么？"),
            "formula_with_conditions",
        )
        self.assertEqual(
            detect_evidence_requirement("如图，弹簧测力计的示数是多少？"),
            "visual_evidence",
        )
        self.assertEqual(
            detect_evidence_requirement("例3应该怎样解答？"),
            "exercise_solution",
        )

    async def test_unit_catalog_query_includes_outline_when_hybrid_search_misses_it(self):
        from core.nodes.retriever import hybrid_retrieve

        outline = {
            "id": 500,
            "text": (
                "【第五单元｜单元目录】\n阅读课文：\n"
                "18 中国石拱桥 / 茅以昇\n19 苏州园林 / 叶圣陶\n"
                "20 人民英雄永垂不朽——瞻仰首都人民英雄纪念碑 / 周定舫\n"
                "21 蝉 / 法布尔\n22 梦回繁华 / 毛宁"
            ),
            "chapter": "第五单元",
            "knowledge_point": "单元目录",
            "chunk_type": "outline",
            "score": 1.0,
            "page": 6,
        }

        class Store:
            def hybrid_search(self, **kwargs):
                return [
                    {
                        "id": 1,
                        "text": "【写作｜说明事物要抓住特征】\n写作\n第五单元",
                        "score": 1.0,
                        "chapter": "写作",
                        "chunk_type": "text",
                        "page": 133,
                    }
                ]

            def search_outline(self, *, unit, subject=None, grade=None, top_k=5):
                if (unit, subject, grade) != ("第五单元", "语文", "八年级"):
                    return []
                return [dict(outline)]

        docs, _sub_queries = await hybrid_retrieve(
            vector_store=Store(),
            query="第五单元有哪些文章，文章叫什么？",
            complexity="simple",
            intent="educational",
            subject="语文",
            grade="八年级",
            evidence_requirement="unit_outline",
        )

        self.assertEqual(docs[0]["id"], outline["id"])
        self.assertEqual(docs[0]["chunk_type"], "outline")
        self.assertTrue(any(doc["id"] == 1 for doc in docs))


class VectorStoreScoreTests(unittest.TestCase):
    def test_rrf_preserves_component_scores_without_mutating_inputs(self):
        from core.vectorestore import K12VectorStore

        store = object.__new__(K12VectorStore)
        dense = [{"id": 1, "text": "a", "score": 0.9, "dense_raw_score": 0.9}]
        sparse = [{"id": 1, "text": "a", "score": 12.0, "sparse_raw_score": 12.0}]

        fused = store._rrf_fusion(dense, sparse, top_k=1)

        self.assertEqual(fused[0]["fusion_score"], 1.0)
        self.assertEqual(fused[0]["score"], 1.0)
        self.assertEqual(fused[0]["dense_raw_score"], 0.9)
        self.assertEqual(fused[0]["sparse_raw_score"], 12.0)
        self.assertEqual(dense[0]["score"], 0.9)
        self.assertEqual(sparse[0]["score"], 12.0)

    def test_multi_query_fusion_does_not_collapse_distinct_docs_without_id(self):
        from core.strategies.multi_query import multi_query_fusion

        fused = multi_query_fusion(
            [
                [{"text": "不同片段A", "score": 0.9}],
                [{"text": "不同片段B", "score": 0.8}],
            ],
            top_k=10,
        )

        self.assertEqual(len(fused), 2)
        self.assertEqual({doc["text"] for doc in fused}, {"不同片段A", "不同片段B"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
