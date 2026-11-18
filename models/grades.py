"""Supported K12 grade labels shared by API and services.

K12 covers primary school through senior high school, ending at grade 12.
"""

GRADE_OPTIONS: tuple[str, ...] = (
    "一年级",
    "二年级",
    "三年级",
    "四年级",
    "五年级",
    "六年级",
    "七年级",
    "八年级",
    "九年级",
    "十年级",
    "十一年级",
    "十二年级",
)

GRADE_OPTIONS_SET = frozenset(GRADE_OPTIONS)


def normalize_required_grade(value: str | None) -> str:
    """Return a supported grade or raise when ingestion metadata is invalid."""
    grade = str(value or "").strip()
    if not grade:
        raise ValueError("请选择年级")
    if grade not in GRADE_OPTIONS_SET:
        raise ValueError("年级必须是一年级至十二年级之一")
    return grade


def normalize_optional_grade(value: str | None) -> str | None:
    """Normalize an optional query grade, where empty means all grades."""
    grade = str(value or "").strip()
    if not grade:
        return None
    return normalize_required_grade(grade)
