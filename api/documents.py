"""文档管理接口：上传、列表、删除文档，支持文件(PDF/MD/TXT)和SQL数据导入"""

from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Request
from models.schemas import (
    DocumentUploadResponse,
    DocumentListResponse,
    SQLImportRequest,
    SQLImportResponse,
)
from models.grades import normalize_required_grade
from services.document_service import DocumentService
from utils.logger import logger

router = APIRouter(prefix="/api/v1/documents", tags=["文档管理"])


def get_document_service(request: Request) -> DocumentService:
    service = getattr(request.app.state, "document_service", None)
    if service is None:
        raise HTTPException(status_code=503, detail="文档服务未初始化")
    return service


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    request: Request,
    file: UploadFile = File(..., description="待上传的文件"),
    subject: str = Form(..., description="学科"),
    grade: str | None = Form(None, description="年级（一年级至十二年级，必填）"),
    chapter: str = Form("", description="章节"),
    strategy: str = Form(
        "recursive",
        description="切片策略：mineru/textbook/recursive/semantic/markdown",
    ),
):
    """上传文档并自动处理入库（PDF/MD/TXT）"""
    document_service: DocumentService = get_document_service(request)

    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    try:
        grade = normalize_required_grade(grade)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    allowed_ext = (".pdf", ".md", ".txt", ".json")
    if not any(file.filename.lower().endswith(ext) for ext in allowed_ext):
        raise HTTPException(status_code=400, detail=f"不支持的文件类型，仅支持: {allowed_ext}")
    if file.filename.lower().endswith(".json") and strategy != "mineru":
        raise HTTPException(
            status_code=400,
            detail="MinerU content_list.json 必须使用 strategy=mineru",
        )
    if strategy == "mineru" and not file.filename.lower().endswith(
        (".pdf", ".json", ".md")
    ):
        raise HTTPException(
            status_code=400,
            detail="MinerU 策略仅支持 PDF、MinerU JSON 或 MinerU Markdown",
        )

    logger.info(f"上传文档: {file.filename}, subject={subject}, grade={grade}")

    try:
        content = await file.read()
        result = await document_service.upload_and_process(
            file_content=content,
            filename=file.filename,
            subject=subject,
            grade=grade,
            chapter=chapter,
            strategy=strategy,
        )
        if result.get("status") != "success":
            return DocumentUploadResponse(
                code=500,
                message=result.get("message", "文档处理失败"),
                data=result,
            )
        return DocumentUploadResponse(data=result)
    except Exception as e:
        logger.error(f"文档上传处理失败: {e}")
        return DocumentUploadResponse(code=500, message=f"处理失败: {str(e)}")


@router.post("/import/sql", response_model=SQLImportResponse)
async def import_sql(req: SQLImportRequest, request: Request):
    """从 SQL 数据库导入：后端连接数据库 → 流式读取 → 清洗 → 切片 → 入库"""
    document_service = get_document_service(request)

    if not req.db_url:
        raise HTTPException(status_code=400, detail="db_url 不能为空")

    if not req.table_name:
        raise HTTPException(status_code=400, detail="table_name 不能为空")

    logger.info(f"SQL 导入: table={req.table_name}, subject={req.subject}, db={req.db_url.split('@')[-1] if '@' in req.db_url else req.db_url}")

    try:
        result = await document_service.import_from_sql(
            db_url=req.db_url,
            table_name=req.table_name,
            subject=req.subject,
            grade=req.grade,
            chapter=req.chapter,
            field_map=req.field_map,
            id_column=req.id_column,
            columns=req.columns,
            where_clause=req.where_clause,
            batch_size=req.batch_size,
            strategy=req.strategy,
        )
        return SQLImportResponse(data=result)
    except Exception as e:
        logger.error(f"SQL 导入失败: {e}")
        return SQLImportResponse(code=500, message=f"导入失败: {str(e)}")


@router.get("/list", response_model=DocumentListResponse)
async def list_documents(request: Request):
    """获取文档列表"""
    document_service = get_document_service(request)
    docs = await document_service.list_documents()
    return DocumentListResponse(data=docs, total=len(docs))


@router.post("/{doc_id}/reindex", response_model=DocumentUploadResponse)
async def reindex_document(doc_id: str, request: Request):
    """从已有 MinerU 解析产物原位重建文档索引。"""
    document_service: DocumentService = get_document_service(request)
    try:
        result = await document_service.reindex_mineru_document(doc_id)
        return DocumentUploadResponse(data=result)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("文档重建失败: doc_id=%s, err=%s", doc_id, exc)
        return DocumentUploadResponse(code=500, message=f"重建失败: {str(exc)}")


@router.delete("/{doc_id}")
async def delete_document(doc_id: str, request: Request):
    """删除文档及其向量数据"""
    document_service = get_document_service(request)
    success = await document_service.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"code": 0, "message": "删除成功"}
