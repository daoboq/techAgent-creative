"""Invoke the isolated MinerU environment from teachAgent."""

from __future__ import annotations

import os
import subprocess
import uuid
import zipfile
from pathlib import Path

from config import settings
from utils.logger import logger


class MineruConversionError(RuntimeError):
    """Raised when external MinerU conversion cannot produce usable output."""


class MineruConverter:
    def __init__(
        self,
        cli_path: str | None = None,
        tier: str | None = None,
        ocr_mode: str | None = None,
        timeout_seconds: int | None = None,
        output_root: str | Path | None = None,
    ) -> None:
        self.cli_path = Path(cli_path or settings.MINERU_CLI)
        self.tier = tier or settings.MINERU_TIER
        self.ocr_mode = ocr_mode or settings.MINERU_OCR_MODE
        self.timeout_seconds = timeout_seconds or settings.MINERU_TIMEOUT_SECONDS
        self.output_root = Path(output_root or settings.MINERU_OUTPUT_DIR).expanduser().resolve()

    def convert_pdf(
        self,
        pdf_path: str | Path,
        *,
        doc_id: str | None = None,
        pages: str = "all",
    ) -> dict[str, str]:
        source = Path(pdf_path).expanduser().resolve()
        if source.suffix.lower() != ".pdf":
            raise MineruConversionError("MinerU 自动转换只接受 PDF 文件")
        if not source.is_file():
            raise MineruConversionError(f"PDF 文件不存在: {source}")
        if not self.cli_path.is_file():
            raise MineruConversionError(
                f"找不到 MinerU CLI: {self.cli_path}；请检查 MINERU_CLI 配置"
            )

        conversion_id = doc_id or str(uuid.uuid4())
        work_dir = self.output_root / conversion_id
        result_dir = work_dir / "result"
        mineru_home = Path(settings.MINERU_HOME).expanduser().resolve()
        mineru_home.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)
        result_dir.mkdir(parents=True, exist_ok=True)

        mineru_python = self.cli_path.with_name(
            "python.exe" if os.name == "nt" else "python"
        )
        if mineru_python.is_file():
            launcher = [
                str(mineru_python),
                "-E",
                "-m",
                "mineru.kit.main",
            ]
        else:
            launcher = [str(self.cli_path)]

        command = [
            *launcher,
            "parse",
            str(source),
            "--format",
            "zip",
            "--tier",
            self.tier,
            "--pages",
            pages,
            "--ocr-mode",
            self.ocr_mode,
            "--output",
            str(work_dir),
        ]
        logger.info(
            "调用 MinerU: source=%s, tier=%s, ocr=%s, pages=%s",
            source.name,
            self.tier,
            self.ocr_mode,
            pages,
        )

        child_env = os.environ.copy()
        # MinerU may need to download its own models on first use.
        child_env.pop("PYTHONHOME", None)
        child_env.pop("PYTHONPATH", None)
        child_env.pop("PYTHONSTARTUP", None)
        child_env.pop("PYTHONEXECUTABLE", None)
        child_env.pop("__PYVENV_LAUNCHER__", None)
        child_env.pop("HF_HUB_OFFLINE", None)
        child_env.pop("TRANSFORMERS_OFFLINE", None)
        child_env.pop("HF_HOME", None)
        child_env.pop("HF_HUB_CACHE", None)
        child_env.pop("TRANSFORMERS_CACHE", None)
        child_env["MINERU_HOME"] = str(mineru_home)
        child_env["VIRTUAL_ENV"] = str(self.cli_path.parent.parent)
        child_env["PATH"] = (
            str(self.cli_path.parent)
            + os.pathsep
            + child_env.get("PATH", "")
        )
        child_env["OPENBLAS_NUM_THREADS"] = "1"
        child_env["OMP_NUM_THREADS"] = "1"
        child_env["MKL_NUM_THREADS"] = "1"
        child_env["NUMEXPR_NUM_THREADS"] = "1"
        child_env["PYTHONIOENCODING"] = "utf-8"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)

        try:
            completed = subprocess.run(
                command,
                cwd=str(work_dir),
                env=child_env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_seconds,
                check=False,
                creationflags=creationflags,
            )
        except subprocess.TimeoutExpired as exc:
            raise MineruConversionError(
                f"MinerU 转换超时（{self.timeout_seconds} 秒）"
            ) from exc
        except OSError as exc:
            raise MineruConversionError(f"MinerU 启动失败: {exc}") from exc

        if completed.stdout:
            logger.debug("MinerU stdout: %s", completed.stdout[-4000:])
        if completed.stderr:
            logger.debug("MinerU stderr: %s", completed.stderr[-4000:])
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            raise MineruConversionError(
                f"MinerU 转换失败，退出码 {completed.returncode}: {detail[-1200:]}"
            )

        archives = sorted(
            work_dir.glob("*.zip"),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not archives:
            raise MineruConversionError("MinerU 未生成 ZIP 输出")
        _safe_extract_zip(archives[0], result_dir)

        middle_json = _find_output(result_dir, "middle_json.json")
        markdown = _find_output(result_dir, "markdown.md")
        structured = _find_output(result_dir, "structured_content.json")
        if middle_json is None and markdown is None:
            raise MineruConversionError(
                "MinerU ZIP 中未找到 middle_json.json 或 markdown.md"
            )

        logger.info(
            "MinerU 转换完成: doc_id=%s, middle_json=%s, markdown=%s",
            conversion_id,
            bool(middle_json),
            bool(markdown),
        )
        return {
            "output_dir": str(result_dir),
            "archive_path": str(archives[0]),
            "middle_json_path": str(middle_json) if middle_json else "",
            "markdown_path": str(markdown) if markdown else "",
            "structured_content_path": str(structured) if structured else "",
        }


def _find_output(root: Path, filename: str) -> Path | None:
    preferred = root / filename
    if preferred.is_file():
        return preferred
    matches = sorted(root.rglob(filename))
    return matches[0] if matches else None


def _safe_extract_zip(archive: Path, target: Path) -> None:
    base = target.resolve()
    with zipfile.ZipFile(archive) as zip_file:
        for member in zip_file.infolist():
            destination = (base / member.filename).resolve()
            if destination != base and base not in destination.parents:
                raise MineruConversionError(
                    f"MinerU ZIP 包含非法路径: {member.filename}"
                )
        zip_file.extractall(base)
