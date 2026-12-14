"""
teachAgent — FastAPI 应用入口

启动方式:
    python main.py                 # 读取 APP_RELOAD 配置后运行
    uvicorn main:app --reload      # 强制开启开发模式热重载

环境变量配置请参考 .env.example 文件。
"""

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import BASE_DIR, settings
from utils.logger import logger


@dataclass
class AppState:
    """Runtime objects shared by API routes through app.state."""

    vector_store: Any
    rag_graph: Any
    rag_service: Any
    document_service: Any


def init_vector_store_sync():
    """
    同步初始化向量存储（Milvus Lite）。
    """
    from core.vectorestore import K12VectorStore

    logger.info("正在初始化向量存储（同步）...")
    vs = K12VectorStore()
    stats = vs.collection_stats
    logger.info(f"向量存储就绪，当前数据量: {stats.get('row_count', 0)} 条")
    return vs


def init_rag_graph_sync(vector_store):
    """同步初始化 LangGraph 工作流"""
    from core.graph import build_rag_graph

    logger.info("正在构建 RAG 工作流...")
    graph = build_rag_graph(vector_store)
    logger.info("RAG 工作流构建完成")
    return graph


def build_app_state(vector_store: Any | None = None, rag_graph: Any | None = None) -> AppState:
    """Build all runtime services for the app."""
    from services.document_service import DocumentService
    from services.rag_service import RAGService

    vector_store = vector_store or init_vector_store_sync()
    rag_graph = rag_graph or init_rag_graph_sync(vector_store)
    return AppState(
        vector_store=vector_store,
        rag_graph=rag_graph,
        rag_service=RAGService(vector_store, rag_graph),
        document_service=DocumentService(vector_store),
    )


def attach_app_state(app: FastAPI, state: AppState) -> None:
    """Attach runtime services to app.state."""
    app.state.vector_store = state.vector_store
    app.state.rag_graph = state.rag_graph
    app.state.rag_service = state.rag_service
    app.state.document_service = state.document_service


async def init_database():
    """初始化业务数据库"""
    from models.db_models import init_db

    logger.info("正在初始化业务数据库...")
    await init_db()
    logger.info("业务数据库就绪")


def register_routers(app: FastAPI) -> None:
    """注册 API 路由"""
    from api import documents, evaluation, rag

    app.include_router(rag.router)
    app.include_router(documents.router)
    app.include_router(evaluation.router)
    logger.info("API 路由注册完成")


def create_app(
    app_state: AppState | None = None,
    *,
    initialize_runtime: bool = True,
) -> FastAPI:
    """Create the FastAPI application without import-time heavy initialization."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info("=========================================")
        logger.info("  teachAgent 启动中...")
        logger.info(f"  Milvus 模式: Lite (文件: {settings.MILVUS_URI})")
        logger.info(f"  Embedding 模型: {settings.EMBEDDING_MODEL}")
        logger.info(f"  LLM 模型: {settings.LLM_MODEL}")
        logger.info(f"  日志级别: {settings.LOG_LEVEL}")
        logger.info("=========================================")

        if app_state is not None:
            attach_app_state(app, app_state)
        elif initialize_runtime:
            attach_app_state(app, build_app_state())

        if initialize_runtime:
            await init_database()

        logger.info("系统启动完成，等待请求...")
        yield
        logger.info("系统关闭中...")

    app = FastAPI(
        title="teachAgent",
        description="基于 RAG 技术的 K12 教育知识工作台，支持文档管理、智能问答和 RAGAS 质量评估。",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.mount(
        "/static",
        StaticFiles(directory=os.path.join(os.path.dirname(__file__), "static")),
        name="static",
    )

    if app_state is not None:
        attach_app_state(app, app_state)

    @app.get("/")
    async def root():
        """返回 UI 界面"""
        html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
        if os.path.exists(html_path):
            return FileResponse(html_path)
        return {
            "app": "teachAgent",
            "version": "1.0.0",
            "status": "running",
            "docs": "/docs",
        }

    @app.get("/health")
    async def health(request: Request):
        """健康检查接口"""
        try:
            from sqlalchemy import text

            from models.db_models import get_session_maker

            vs = getattr(request.app.state, "vector_store", None)
            if vs is None:
                return {"status": "unhealthy", "error": "vector_store not initialized"}
            stats = vs.collection_stats
            session_maker = get_session_maker()
            async with session_maker() as session:
                await session.execute(text("SELECT 1"))
            return {
                "status": "healthy",
                "vector_store": stats,
                "database": "ok",
                "llm_configured": bool(settings.LLM_API_KEY),
            }
        except Exception as e:
            return {"status": "unhealthy", "error": str(e)}

    register_routers(app)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    logger.info(f"启动服务器: {settings.APP_HOST}:{settings.APP_PORT}")
    if settings.APP_RELOAD:
        logger.info("开发模式热重载已启用，仅监听 Python 文件")
        # Reloader 子进程会继承该变量，避免用户级 Python 包覆盖项目环境依赖。
        os.environ["PYTHONNOUSERSITE"] = "1"
        uvicorn.run(
            "main:app",
            host=settings.APP_HOST,
            port=settings.APP_PORT,
            reload=True,
            reload_dirs=[BASE_DIR],
            reload_includes=["*.py"],
            reload_excludes=[
                "test/*",
                "scripts/*",
                ".run/*",
                "data/*",
                "uploaded_docs/*",
                "sample_docs/*",
            ],
            reload_delay=1.0,
            log_level=settings.LOG_LEVEL.lower(),
        )
    else:
        runtime_app = create_app(app_state=build_app_state())
        uvicorn.run(
            runtime_app,
            host=settings.APP_HOST,
            port=settings.APP_PORT,
            reload=False,
            log_level=settings.LOG_LEVEL.lower(),
        )
