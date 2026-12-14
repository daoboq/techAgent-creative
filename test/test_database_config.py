"""Business database configuration tests."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy.engine import make_url

from config import build_mysql_database_url
from models.db_models import redact_database_url


class DatabaseConfigurationTests(unittest.TestCase):
    def test_mysql_url_encodes_credentials(self):
        url = build_mysql_database_url(
            host="127.0.0.1",
            port=3306,
            user="tech@agent",
            password="p@ss:/#word",
            database="teachagent",
            charset="utf8mb4",
        )
        parsed = make_url(url)

        self.assertEqual("mysql+aiomysql", parsed.drivername)
        self.assertEqual("tech@agent", parsed.username)
        self.assertEqual("p@ss:/#word", parsed.password)
        self.assertEqual("teachagent", parsed.database)

    def test_database_url_is_redacted_for_logs(self):
        url = "mysql+aiomysql://teachagent:top-secret@127.0.0.1:3306/teachagent"

        redacted = redact_database_url(url)

        self.assertNotIn("top-secret", redacted)
        self.assertIn("***", redacted)
        self.assertIn("/teachagent", redacted)


if __name__ == "__main__":
    unittest.main()
