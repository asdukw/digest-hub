"""PDF paper/textbook handler via MinerU."""

from __future__ import annotations

import logging
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Callable
from urllib.parse import unquote

from digest_hub.config import Config
from digest_hub.handlers.base import (
    BaseHandler,
    DigestResult,
    Task,
    format_yaml_frontmatter,
)
from digest_hub.state import utc_now_iso

logger = logging.getLogger(__name__)

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".svg"}

# Markdown image syntax: ![alt](path "optional title")
_MD_IMAGE_RE = re.compile(r'(!\[[^\]]*\]\()([^)\s]+)([^)]*\))')
# HTML img tag syntax: <img ... src="path" ...>
_HTML_IMG_RE = re.compile(r'(<img\b[^>]*?\bsrc=["\'])([^"\']+)(["\'])', re.IGNORECASE)


def _default_command_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def _is_external_ref(ref: str) -> bool:
    lowered = ref.strip().lower()
    return lowered.startswith(("http://", "https://", "data:", "mailto:", "#"))


class PdfHandler(BaseHandler):
    """Copy PDF to local workdir, run MinerU, copy assets, and rewrite image links."""

    def __init__(self, command_runner: CommandRunner | None = None) -> None:
        self._run = command_runner or _default_command_runner

    def _build_mineru_command(
        self,
        local_pdf: Path,
        mineru_out: Path,
        config: Config,
    ) -> list[str]:
        cmd = [
            "mineru",
            "-p",
            str(local_pdf),
            "-o",
            str(mineru_out),
        ]
        if config.mineru.backend:
            cmd.extend(["-b", config.mineru.backend])
        if config.mineru.method:
            cmd.extend(["-m", config.mineru.method])
        if config.mineru.lang:
            cmd.extend(["-l", config.mineru.lang])
        if config.mineru.extra_args:
            cmd.extend(str(a) for a in config.mineru.extra_args)
        return cmd

    def _find_generated_markdown(self, mineru_out: Path, stem: str) -> Path:
        md_files = sorted(mineru_out.rglob("*.md"))
        if not md_files:
            raise RuntimeError(
                f"MinerU finished without producing any Markdown file in {mineru_out}"
            )
        # Prefer exact stem match, otherwise pick the largest Markdown file
        for candidate in md_files:
            if candidate.stem == stem:
                return candidate
        return max(md_files, key=lambda p: p.stat().st_size)

    def _copy_and_rewrite_assets(
        self,
        markdown_text: str,
        md_dir: Path,
        mineru_out: Path,
        outbox_dir: Path,
    ) -> tuple[str, list[Path]]:
        assets_dir = outbox_dir / "assets"
        copied_map: dict[Path, str] = {}
        used_names: set[str] = set()
        copied_paths: list[Path] = []

        def copy_image(src: Path) -> str:
            resolved = src.resolve()
            if resolved in copied_map:
                return copied_map[resolved]
            assets_dir.mkdir(parents=True, exist_ok=True)
            name = resolved.name
            if name in used_names:
                stem = resolved.stem
                suffix = resolved.suffix
                counter = 2
                while f"{stem}-{counter}{suffix}" in used_names:
                    counter += 1
                name = f"{stem}-{counter}{suffix}"
            used_names.add(name)
            dest = assets_dir / name
            shutil.copy2(resolved, dest)
            rel_ref = f"assets/{name}"
            copied_map[resolved] = rel_ref
            copied_paths.append(dest)
            return rel_ref

        def resolve_ref(raw_ref: str) -> Path | None:
            cleaned = unquote(raw_ref.strip()).lstrip("./")
            candidates = [
                md_dir / raw_ref.strip(),
                md_dir / cleaned,
                md_dir / "images" / Path(cleaned).name,
                mineru_out / cleaned,
            ]
            for cand in candidates:
                if cand.is_file():
                    return cand
            # Fallback: search by filename inside mineru_out
            basename = Path(cleaned).name
            if basename:
                matches = list(mineru_out.rglob(basename))
                for match in matches:
                    if match.is_file():
                        return match
            return None

        def replace_md(match: re.Match[str]) -> str:
            prefix, target, suffix = match.group(1), match.group(2), match.group(3)
            if _is_external_ref(target):
                return match.group(0)
            found = resolve_ref(target)
            if found is None:
                return match.group(0)
            new_ref = copy_image(found)
            return f"{prefix}{new_ref}{suffix}"

        def replace_html(match: re.Match[str]) -> str:
            prefix, target, suffix = match.group(1), match.group(2), match.group(3)
            if _is_external_ref(target):
                return match.group(0)
            found = resolve_ref(target)
            if found is None:
                return match.group(0)
            new_ref = copy_image(found)
            return f"{prefix}{new_ref}{suffix}"

        rewritten = _MD_IMAGE_RE.sub(replace_md, markdown_text)
        rewritten = _HTML_IMG_RE.sub(replace_html, rewritten)

        # Also copy any unreferenced images sitting inside md_dir/images/ so no extracted figures are lost
        images_dir = md_dir / "images"
        if images_dir.is_dir():
            for img in sorted(images_dir.iterdir()):
                if img.is_file() and img.suffix.lower() in IMAGE_EXTENSIONS:
                    copy_image(img)

        return rewritten, copied_paths

    def handle(
        self,
        task: Task,
        workdir: Path,
        outbox_dir: Path,
        config: Config,
    ) -> DigestResult:
        if task.source_path is None or not task.source_path.is_file():
            raise FileNotFoundError(f"PDF source file not found: {task.source_path}")

        task_workdir = workdir / task.task_id
        task_workdir.mkdir(parents=True, exist_ok=True)
        local_pdf = task_workdir / task.source_path.name
        shutil.copy2(task.source_path, local_pdf)

        mineru_out = task_workdir / "mineru_out"
        mineru_out.mkdir(parents=True, exist_ok=True)

        cmd = self._build_mineru_command(local_pdf, mineru_out, config)
        logger.info("Parsing PDF via MinerU: %s", local_pdf.name)
        proc = self._run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(
                f"MinerU failed (exit {proc.returncode}) for {local_pdf.name}:\n"
                f"{proc.stderr or proc.stdout}"
            )

        generated_md = self._find_generated_markdown(mineru_out, local_pdf.stem)
        body = generated_md.read_text(encoding="utf-8", errors="replace").strip()

        rewritten_body, assets = self._copy_and_rewrite_assets(
            markdown_text=body,
            md_dir=generated_md.parent,
            mineru_out=mineru_out,
            outbox_dir=outbox_dir,
        )

        title = task.title or local_pdf.stem
        metadata: dict[str, Any] = {
            "type": "pdf",
            "title": title,
            "source_file": task.source_path.name,
            "mineru_backend": config.mineru.backend,
            "mineru_method": config.mineru.method,
            "asset_count": len(assets),
            "created_at": utc_now_iso(),
        }
        frontmatter = format_yaml_frontmatter(metadata)
        raw_md = f"{frontmatter}\n{rewritten_body}\n"

        return DigestResult(
            raw_markdown=raw_md,
            title=title,
            source_type="pdf",
            prompt_kind="paper",
            metadata=metadata,
            assets=assets,
        )
