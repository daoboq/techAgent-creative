"""Regression tests for the remote Milvus standalone integration."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class _FakeSchema:
    def __init__(self):
        self.fields = []

    def add_field(self, *args, **kwargs):
        self.fields.append((args, kwargs))


class _FakeIndexParams:
    def __init__(self):
        self.indexes = []

    def add_index(self, **kwargs):
        self.indexes.append(kwargs)


class _FakeMilvusClient:
    instances = []

    def __init__(self, uri, token=""):
        self.uri = uri
        self.token = token
        self.events = []
        self.search_kwargs = None
        self.existing_indexes = []
        self.existing_collection = False
        _FakeMilvusClient.instances.append(self)

    @staticmethod
    def create_schema(**kwargs):
        return _FakeSchema()

    def has_collection(self, collection_name):
        self.events.append(("has_collection", collection_name))
        return self.existing_collection

    def create_collection(self, collection_name, schema, **kwargs):
        self.events.append(("create_collection", collection_name, kwargs))

    def prepare_index_params(self):
        return _FakeIndexParams()

    def list_indexes(self, collection_name):
        self.events.append(("list_indexes", collection_name))
        return list(self.existing_indexes)

    def create_index(self, collection_name, index_params):
        self.events.append(("create_index", collection_name, index_params.indexes))

    def load_collection(self, collection_name):
        self.events.append(("load_collection", collection_name))

    def query(self, **kwargs):
        self.events.append(("query", kwargs))
        if kwargs.get("output_fields") == ["count(*)"]:
            return [{"count(*)": 1}]
        return [
            {
                "id": 1,
                "chunk_text": "数学教材",
                "doc_id": "doc-1",
                "subject": "数学",
                "grade": "七年级",
                "chapter": "",
                "knowledge_point": "",
                "source_file": "lesson.txt",
                "file_type": "txt",
                "page": 1,
            }
        ]

    def search(self, **kwargs):
        self.search_kwargs = kwargs
        return [[]]

    def get_collection_stats(self, collection_name):
        return {"row_count": 0}


class RemoteMilvusInitializationTests(unittest.TestCase):
    def setUp(self):
        _FakeMilvusClient.instances.clear()

    def _create_store(self, client_cls=_FakeMilvusClient):
        from core import vectorestore

        with (
            patch.object(vectorestore, "MilvusClient", client_cls),
            patch.object(vectorestore, "get_embedding_model", return_value=object()),
            patch.object(vectorestore, "get_embedding_dim", return_value=3),
        ):
            return vectorestore.K12VectorStore()

    def test_new_collection_uses_strong_consistency_and_loads_after_index(self):
        store = self._create_store()
        client = store.milvus_client

        self.assertEqual("http://127.0.0.1:19530", client.uri)
        create_call = next(event for event in client.events if event[0] == "create_collection")
        self.assertEqual("Strong", create_call[2]["consistency_level"])

        index_position = next(
            index for index, event in enumerate(client.events) if event[0] == "create_index"
        )
        load_position = next(
            index for index, event in enumerate(client.events) if event[0] == "load_collection"
        )
        query_position = next(
            index for index, event in enumerate(client.events) if event[0] == "query"
        )
        self.assertLess(index_position, load_position)
        self.assertLess(load_position, query_position)

        index_call = client.events[index_position]
        self.assertEqual("IVF_FLAT", index_call[2][0]["index_type"])
        self.assertEqual("COSINE", index_call[2][0]["metric_type"])
        self.assertIsNotNone(store.bm25)

    def test_existing_collection_checks_index_before_loading(self):
        class ExistingCollectionClient(_FakeMilvusClient):
            def __init__(self, uri, token=""):
                super().__init__(uri, token)
                self.existing_collection = True
                self.existing_indexes = ["vector"]

        store = self._create_store(ExistingCollectionClient)
        client = store.milvus_client

        self.assertNotIn("create_collection", [event[0] for event in client.events])
        list_position = next(
            index for index, event in enumerate(client.events) if event[0] == "list_indexes"
        )
        load_position = next(
            index for index, event in enumerate(client.events) if event[0] == "load_collection"
        )
        self.assertLess(list_position, load_position)

    def test_dense_search_uses_ivf_flat_nprobe_parameter(self):
        from core import vectorestore

        store = self._create_store()
        with patch.object(vectorestore, "embed_query", return_value=[0.1, 0.2, 0.3]):
            store._dense_search("数学问题", "", 5)

        search_params = store.milvus_client.search_kwargs["search_params"]
        self.assertEqual("COSINE", search_params["metric_type"])
        self.assertEqual({"nprobe": 10}, search_params["params"])

    def test_collection_stats_uses_strong_consistent_count_query(self):
        store = self._create_store()

        self.assertEqual({"row_count": 1}, store.collection_stats)


if __name__ == "__main__":
    unittest.main(verbosity=2)
