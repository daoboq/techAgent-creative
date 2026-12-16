"""Initialize the MySQL business database and techAgent tables."""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import create_async_engine

from config import settings
from models.db_models import get_engine, init_db, redact_database_url


EXPECTED_TABLES = {
    "documents",
    "qa_records",
    "auto_eval_samples",
    "evaluation_records",
}
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_-]+$")


async def initialize_mysql(skip_create: bool = False) -> list[str]:
    database_url = make_url(settings.DATABASE_URL)
    if database_url.get_backend_name() != "mysql":
        raise RuntimeError(
            "当前 DATABASE_URL 不是 MySQL 连接。请移除 DATABASE_URL 覆盖，"
            "或将其设置为 mysql+aiomysql://...。"
        )

    database_name = database_url.database or ""
    if not IDENTIFIER_RE.fullmatch(database_name):
        raise RuntimeError(
            "数据库名只能包含字母、数字、下划线和连字符，请检查 MYSQL_DATABASE。"
        )

    if not skip_create:
        admin_engine = create_async_engine(
            database_url.set(database=None),
            pool_pre_ping=True,
        )
        try:
            async with admin_engine.begin() as connection:
                await connection.execute(
                    text(
                        f"CREATE DATABASE IF NOT EXISTS `{database_name}` "
                        "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
                    )
                )
        finally:
            await admin_engine.dispose()

    await init_db()

    engine = get_engine()
    try:
        async with engine.connect() as connection:
            tables = await connection.run_sync(
                lambda sync_connection: inspect(sync_connection).get_table_names()
            )
    finally:
        await engine.dispose()

    missing = sorted(EXPECTED_TABLES.difference(tables))
    if missing:
        raise RuntimeError(f"数据库表初始化不完整，缺少: {', '.join(missing)}")
    return sorted(EXPECTED_TABLES.intersection(tables))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="初始化 MySQL 业务数据库并创建 techAgent 数据表"
    )
    parser.add_argument(
        "--skip-create",
        action="store_true",
        help="跳过 CREATE DATABASE，仅初始化已有数据库中的表",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        tables = asyncio.run(initialize_mysql(skip_create=args.skip_create))
    except Exception as exc:
        print(f"MySQL 初始化失败: {exc}")
        print("请检查 .env.local 中的 MYSQL_* 配置、账号权限，以及 MySQL 容器或本地服务是否正在运行。")
        return 1

    print(f"MySQL 已就绪: {redact_database_url(settings.DATABASE_URL)}")
    print(f"已创建或确认数据表: {', '.join(tables)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
