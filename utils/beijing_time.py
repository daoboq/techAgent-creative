"""北京时间工具。"""

from datetime import datetime, timedelta, timezone


BEIJING_TZ = timezone(timedelta(hours=8), name="Asia/Shanghai")


def beijing_now() -> datetime:
    """返回适用于 MySQL DATETIME 字段的无时区北京时间。"""
    return datetime.now(BEIJING_TZ).replace(tzinfo=None)


def beijing_now_iso() -> str:
    """返回带 +08:00 时区偏移的 ISO 8601 北京时间。"""
    return datetime.now(BEIJING_TZ).isoformat(timespec="seconds")
