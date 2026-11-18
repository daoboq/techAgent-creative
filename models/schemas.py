"""Pydantic 数据模型：API 请求/响应 Schema"""

from pydantic import BaseModel, Field, field_validator
from typing import Any

from models.grades import normalize_optional_grade, normalize_required_grade


# ==================== 问答接口 ====================

class AskRequest(BaseModel):
    """问答请求"""
    query: str = Field(..., description="用户问题", min_length=1, max_length=2000)
    subject: str | None = Field(None, description="学科过滤（如：数学）")
    grade: str | None = Field(
        None,
        description="年级过滤（一年级至十二年级；留空表示全部）",
    )
    user_id: str | None = Field(None, description="用户 ID")
    session_id: str | None = Field(None, description="会话 ID")
    stream: bool = Field(False, description="是否流式输出")

    @field_validator("grade")
    @classmethod
    def validate_grade(cls, value: str | None) -> str | None:
        return normalize_optional_grade(value)


class Reference(BaseModel):
    """引用来源"""
    chunk_id: int | None = None
    text: str = ""
    source: str = ""
    score: float = 0.0
    subject: str = ""
    grade: str = ""


class AskResponse(BaseModel):
    """问答响应"""
    code: int = 0
    message: str = "success"
    data: dict[str, Any] | None = None


# ==================== 文档管理接口 ====================

class DocumentUploadResponse(BaseModel):
    """文档上传响应"""
    code: int = 0
    message: str = "success"
    data: dict | None = None


class DocumentListResponse(BaseModel):
    """文档列表响应"""
    code: int = 0
    data: list[dict] = []
    total: int = 0


# ==================== SQL 数据导入 ====================

class SQLImportRequest(BaseModel):
    """SQL 数据导入请求：提供数据库连接信息，由后端连接数据库流式读取"""
    db_url: str = Field(..., description="数据库连接串，如 mysql+pymysql://user:pass@host:3306/db")
    table_name: str = Field(..., description="源表名")
    subject: str = Field(..., description="学科")
    grade: str = Field(..., description="年级（一年级至十二年级，必填）")
    chapter: str = Field("", description="章节")
    field_map: dict[str, str] | None = Field(None, description="字段中文映射，如 {'name': '商品', 'price': '价格'}")
    id_column: str = Field("id", description="主键列名，用于游标分页")
    columns: list[str] | None = Field(None, description="需要查询的列，不传默认 SELECT *")
    where_clause: str = Field("", description="附加 WHERE 条件，如 status='active'")
    batch_size: int = Field(1000, description="每批读取行数")
    strategy: str = Field(
        "recursive",
        description="切片策略 (mineru/textbook/recursive/semantic/markdown)",
    )

    @field_validator("grade")
    @classmethod
    def validate_grade(cls, value: str) -> str:
        return normalize_required_grade(value)


class SQLImportResponse(BaseModel):
    """SQL 导入响应"""
    code: int = 0
    message: str = "success"
    data: dict | None = None
