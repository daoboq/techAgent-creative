"""项目管理 CLI 的轻量回归测试。"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = PROJECT_ROOT / "scripts" / "techAgent.py"
ROOT_COMMAND_PATH = PROJECT_ROOT / "techAgent"


def load_cli_module():
    spec = importlib.util.spec_from_file_location("techAgent_cli", CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ProjectCliTests(unittest.TestCase):
    def setUp(self):
        self.cli = load_cli_module()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        (self.root / ".env.example").write_text("APP_PORT=8000\n", encoding="utf-8")
        (self.root / "sample_docs").mkdir()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_parser_registers_new_user_and_daily_commands(self):
        parser = self.cli.build_parser()
        help_text = parser.format_help()

        for command in [
            "help",
            "setup",
            "db-init",
            "start",
            "stop",
            "restart",
            "status",
            "health",
            "logs",
            "open",
            "list-docs",
            "reindex-mineru",
            "upload-samples",
            "delete-samples",
            "ask",
            "as",
            "test",
            "eval-sample",
        ]:
            self.assertIn(command, help_text)

    def test_reindex_mineru_defaults_to_dry_run_and_supports_doc_filter(self):
        parser = self.cli.build_parser()

        preview = parser.parse_args(["reindex-mineru"])
        self.assertFalse(preview.apply)
        self.assertIsNone(preview.doc_id)

        apply = parser.parse_args(
            ["reindex-mineru", "--doc-id", "doc-1", "--apply"]
        )
        self.assertTrue(apply.apply)
        self.assertEqual(apply.doc_id, "doc-1")

    def test_upload_samples_requires_grade(self):
        parser = self.cli.build_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args(["upload-samples"])

        args = parser.parse_args(["upload-samples", "--grade", "十年级"])
        self.assertEqual("十年级", args.grade)

    def test_start_and_restart_accept_reload_overrides(self):
        parser = self.cli.build_parser()

        self.assertIsNone(parser.parse_args(["start"]).reload)
        self.assertTrue(parser.parse_args(["start", "--reload"]).reload)
        self.assertFalse(parser.parse_args(["restart", "--no-reload"]).reload)

        with self.assertRaises(SystemExit):
            parser.parse_args(["start", "--reload", "--no-reload"])

    def test_help_subcommand_prints_operations(self):
        stdout = StringIO()

        with redirect_stdout(stdout):
            exit_code = self.cli.main(["help"])

        output = stdout.getvalue()
        self.assertEqual(0, exit_code)
        self.assertIn("techAgent 本地项目管理 CLI", output)
        self.assertIn("upload-samples", output)
        self.assertIn("delete-samples", output)

    def test_root_command_script_delegates_to_python_cli(self):
        self.assertTrue(ROOT_COMMAND_PATH.exists())
        content = ROOT_COMMAND_PATH.read_text(encoding="utf-8")
        self.assertIn("scripts/techAgent.py", content)
        self.assertIn('"$@"', content)

    def test_setup_env_creates_local_env_from_example_without_overwriting(self):
        env_path = self.root / ".env.local"

        created = self.cli.ensure_env_file(self.root)
        self.assertTrue(created)
        self.assertEqual("APP_PORT=8000\n", env_path.read_text(encoding="utf-8"))

        env_path.write_text("APP_PORT=9000\n", encoding="utf-8")
        created_again = self.cli.ensure_env_file(self.root)
        self.assertFalse(created_again)
        self.assertEqual("APP_PORT=9000\n", env_path.read_text(encoding="utf-8"))

    def test_read_env_file_prefers_local_file_over_compatibility_file(self):
        (self.root / ".env").write_text("APP_PORT=8000\nONLY_BASE=base\n", encoding="utf-8")
        (self.root / ".env.local").write_text("APP_PORT=9000\n", encoding="utf-8")

        values = self.cli.read_env_file(self.root)

        self.assertEqual("9000", values["APP_PORT"])
        self.assertEqual("base", values["ONLY_BASE"])

    def test_runtime_paths_are_kept_under_run_directory(self):
        paths = self.cli.RuntimePaths.from_root(self.root)

        self.assertEqual(self.root / ".run", paths.run_dir)
        self.assertEqual(self.root / ".run" / "techAgent.pid", paths.pid_file)
        self.assertEqual(self.root / ".run" / "techAgent.log", paths.log_file)
        self.assertEqual(self.root / ".run" / "sample-docs.json", paths.sample_manifest)

    def test_missing_pid_is_not_reported_as_running(self):
        self.assertTrue(self.cli.process_is_running(os.getpid()))
        self.assertFalse(self.cli.process_is_running(2_147_483_647))

    def test_sample_manifest_round_trips_uploaded_document_ids(self):
        paths = self.cli.RuntimePaths.from_root(self.root)
        records = [
            {"id": "doc-1", "file": "sample_docs/a.md"},
            {"id": "doc-2", "file": "sample_docs/b.txt"},
        ]

        self.cli.write_sample_manifest(paths, records)

        self.assertEqual(records, self.cli.read_sample_manifest(paths))

    def test_delete_samples_uses_manifest_ids_and_document_endpoint(self):
        paths = self.cli.RuntimePaths.from_root(self.root)
        self.cli.write_sample_manifest(
            paths,
            [
                {"id": "doc-1", "file": "sample_docs/a.md"},
                {"id": "doc-2", "file": "sample_docs/b.txt"},
            ],
        )
        calls = []

        class FakeHttpClient:
            def delete_json(self, url):
                calls.append(url)
                return {"code": 0, "message": "删除成功"}

        deleted = self.cli.delete_sample_documents(
            base_url="http://127.0.0.1:8000",
            paths=paths,
            http_client=FakeHttpClient(),
        )

        self.assertEqual(2, deleted)
        self.assertEqual(
            [
                "http://127.0.0.1:8000/api/v1/documents/doc-1",
                "http://127.0.0.1:8000/api/v1/documents/doc-2",
            ],
            calls,
        )
        self.assertFalse(paths.sample_manifest.exists())

    def test_as_command_delegates_to_auto_sample_evaluation_cli(self):
        calls = []

        def fake_run(command, cwd):
            calls.append((command, cwd))
            return subprocess.CompletedProcess(command, 0)

        original_run = self.cli.subprocess.run
        try:
            self.cli.subprocess.run = fake_run
            exit_code = self.cli.main(
                [
                    "--root",
                    str(self.root),
                    "as",
                    "--limit",
                    "3",
                    "--subject",
                    "数学",
                    "--grade",
                    "七年级",
                    "--metrics",
                    "faithfulness,answer_relevancy",
                    "--name",
                    "auto_test",
                    "--no-save",
                ]
            )
        finally:
            self.cli.subprocess.run = original_run

        self.assertEqual(0, exit_code)
        command, cwd = calls[0]
        self.assertEqual(Path(cwd).resolve(), self.root.resolve())
        self.assertEqual(command[1:4], ["evaluation/cli.py", "evaluate-auto", "--limit"])
        self.assertIn("3", command)
        self.assertIn("--no-save", command)
        self.assertIn("faithfulness,answer_relevancy", command)


if __name__ == "__main__":
    unittest.main(verbosity=2)
