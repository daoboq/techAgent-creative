"""北京时间字段默认值回归测试。"""

from __future__ import annotations

import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.beijing_time import beijing_now, beijing_now_iso


class BeijingTimeHelperTests(unittest.TestCase):
    def test_beijing_now_is_utc_plus_eight_and_naive(self):
        utc_now = datetime.now(timezone.utc).replace(tzinfo=None)
        local_now = beijing_now()

        self.assertIsNone(local_now.tzinfo)
        self.assertAlmostEqual(
            (local_now - utc_now).total_seconds(),
            8 * 60 * 60,
            delta=2,
        )

    def test_beijing_now_iso_contains_utc_plus_eight_offset(self):
        value = beijing_now_iso()

        self.assertTrue(value.endswith("+08:00"))
        self.assertIsNotNone(datetime.fromisoformat(value).tzinfo)


class BeijingTimeDatabaseDefaultTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from config import settings
        from models import db_models

        self._original_database_url = settings.DATABASE_URL
        self._tmpdir = tempfile.TemporaryDirectory()
        db_path = Path(self._tmpdir.name) / "beijing-time.db"
        settings.DATABASE_URL = f"sqlite+aiosqlite:///{db_path}"
        if db_models._engine is not None:
            await db_models._engine.dispose()
        db_models._engine = None
        db_models._session_maker = None
        await db_models.init_db()

    async def asyncTearDown(self):
        from config import settings
        from models import db_models

        if db_models._engine is not None:
            await db_models._engine.dispose()
        db_models._engine = None
        db_models._session_maker = None
        settings.DATABASE_URL = self._original_database_url
        self._tmpdir.cleanup()

    async def test_qa_and_auto_eval_created_at_default_to_beijing_time(self):
        from sqlalchemy import select

        from models.db_models import AutoEvalSample, QARecord, get_session_maker

        before = beijing_now() - timedelta(seconds=1)
        session_maker = get_session_maker()
        async with session_maker() as session:
            qa_record = QARecord(user_id="u-1", query="测试问题", answer="测试回答")
            auto_sample = AutoEvalSample(question="测试问题", answer="测试回答")
            session.add_all([qa_record, auto_sample])
            await session.commit()

        after = beijing_now() + timedelta(seconds=1)
        async with session_maker() as session:
            saved_qa = (
                await session.execute(select(QARecord).where(QARecord.id == qa_record.id))
            ).scalar_one()
            saved_sample = (
                await session.execute(
                    select(AutoEvalSample).where(AutoEvalSample.id == auto_sample.id)
                )
            ).scalar_one()

        self.assertGreaterEqual(saved_qa.created_at, before)
        self.assertLessEqual(saved_qa.created_at, after)
        self.assertGreaterEqual(saved_sample.created_at, before)
        self.assertLessEqual(saved_sample.created_at, after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
