"""Batch runner orchestrating workspace recovery, handlers, summarization, and notifications."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
import shutil
import tempfile
import time
import traceback
from typing import Any

from digest_hub.config import Config, load_config
from digest_hub.handlers import (
    BaseHandler,
    MediaHandler,
    PdfHandler,
    Task,
    TaskType,
    UrlHandler,
    WhisperTranscriber,
)
from digest_hub.notify import send_notification
from digest_hub.state import (
    claim_task,
    complete_task,
    discover_tasks,
    fail_task,
    init_workspace,
    recover_stale_tasks,
    resolve_outbox_dir,
    utc_now_iso,
)
from digest_hub.summarizer import Summarizer, SummarizerError

logger = logging.getLogger(__name__)


@dataclass
class BatchSummary:
    root: str
    total: int = 0
    succeeded: int = 0
    failed: int = 0
    recovered: int = 0
    dry_run: bool = False
    results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "total": self.total,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "recovered": self.recovered,
            "dry_run": self.dry_run,
            "results": self.results,
        }


def _build_default_handlers(config: Config) -> dict[TaskType, BaseHandler]:
    shared_transcriber = WhisperTranscriber(config.whisper)
    return {
        TaskType.URL: UrlHandler(transcriber=shared_transcriber),
        TaskType.MEDIA: MediaHandler(transcriber=shared_transcriber),
        TaskType.PDF: PdfHandler(),
    }


def run_batch(
    drive_root: Path | str,
    workdir: Path | str | None = None,
    dry_run: bool = False,
    no_llm: bool = False,
    config: Config | None = None,
    handlers: dict[TaskType, BaseHandler] | None = None,
    summarizer: Summarizer | None = None,
) -> BatchSummary:
    """Execute all pending tasks in the Google Drive workspace."""
    root = init_workspace(drive_root)
    cfg = config if config is not None else load_config(drive_root=root)
    if cfg.drive_root is None:
        cfg.drive_root = root
    if no_llm:
        cfg.llm.enabled = False

    stale_seconds = cfg.pipeline.stale_processing_minutes * 60.0
    summary = BatchSummary(root=str(root), dry_run=dry_run)

    if dry_run:
        tasks = discover_tasks(root)
        summary.total = len(tasks)
        for task in tasks:
            summary.results.append(
                {
                    "task_id": task.task_id,
                    "task_type": task.task_type.value,
                    "title": task.title,
                    "status": "dry_run",
                }
            )
        logger.info("Dry-run: found %d task(s) in %s", len(tasks), root / "inbox")
        return summary

    recovered_items = recover_stale_tasks(root, stale_after_seconds=stale_seconds)
    summary.recovered = len(recovered_items)

    tasks = discover_tasks(root)
    summary.total = len(tasks)
    if not tasks:
        logger.info("Inbox is empty (%s). Nothing to process.", root / "inbox")
        return summary

    active_handlers = handlers if handlers is not None else _build_default_handlers(cfg)
    active_summarizer = summarizer if summarizer is not None else Summarizer(cfg)

    base_workdir = (
        Path(workdir)
        if workdir is not None
        else Path(tempfile.gettempdir()) / "digest-hub-work"
    )
    base_workdir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        started = time.monotonic()
        claimed, proc_task_dir = claim_task(root, task)
        task_workdir = base_workdir / claimed.task_id
        try:
            handler = active_handlers.get(claimed.task_type)
            if handler is None:
                raise RuntimeError(f"No handler registered for task type {claimed.task_type.value}")

            staging_outbox = task_workdir / "outbox_staging"
            staging_outbox.mkdir(parents=True, exist_ok=True)
            result = handler.handle(claimed, base_workdir, staging_outbox, cfg)

            outbox_dir = resolve_outbox_dir(root, claimed)
            staged_assets = staging_outbox / "assets"
            if staged_assets.is_dir():
                dest_assets = outbox_dir / "assets"
                dest_assets.mkdir(parents=True, exist_ok=True)
                for asset_file in staged_assets.iterdir():
                    if asset_file.is_file():
                        shutil.copy2(asset_file, dest_assets / asset_file.name)

            raw_path = outbox_dir / "raw.md"
            raw_path.write_text(result.raw_markdown, encoding="utf-8")

            note_written = False
            llm_error: str | None = None
            try:
                note_md = active_summarizer.summarize(
                    result.raw_markdown,
                    prompt_kind=result.prompt_kind,
                    title=result.title,
                )
                if note_md:
                    (outbox_dir / "note.md").write_text(note_md, encoding="utf-8")
                    note_written = True
            except SummarizerError as exc:
                llm_error = str(exc)
                logger.warning(
                    "LLM summarization failed for %s (raw.md preserved): %s",
                    claimed.task_id,
                    exc,
                )

            elapsed = round(time.monotonic() - started, 2)
            meta: dict[str, Any] = {
                "task_id": claimed.task_id,
                "task_type": claimed.task_type.value,
                "fingerprint": claimed.fingerprint,
                "slug": claimed.slug,
                "title": result.title,
                "source_type": result.source_type,
                "source_url": claimed.source_url,
                "source_file": claimed.source_path.name if claimed.source_path else None,
                "manifest_name": claimed.manifest_name,
                "raw_file": "raw.md",
                "note_file": "note.md" if note_written else None,
                "assets": [f"assets/{p.name}" for p in result.assets],
                "llm_error": llm_error,
                "elapsed_seconds": elapsed,
                "completed_at": utc_now_iso(),
                "handler_metadata": result.metadata,
            }
            (outbox_dir / "meta.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

            complete_task(
                root,
                claimed,
                proc_task_dir,
                keep_source_in_done=cfg.pipeline.keep_source_in_done,
            )
            summary.succeeded += 1
            summary.results.append(
                {
                    "task_id": claimed.task_id,
                    "task_type": claimed.task_type.value,
                    "title": result.title,
                    "status": "succeeded",
                    "outbox_dir": str(outbox_dir),
                    "note_generated": note_written,
                    "elapsed_seconds": elapsed,
                }
            )
            logger.info(
                "Completed [%s] -> %s (note.md=%s, %.2fs)",
                claimed.task_id,
                outbox_dir.name,
                note_written,
                elapsed,
            )
        except Exception as exc:
            elapsed = round(time.monotonic() - started, 2)
            tb = traceback.format_exc()
            failed_dir = fail_task(root, claimed, proc_task_dir, tb)
            summary.failed += 1
            summary.results.append(
                {
                    "task_id": claimed.task_id,
                    "task_type": claimed.task_type.value,
                    "title": claimed.title,
                    "status": "failed",
                    "error": str(exc),
                    "failed_dir": str(failed_dir),
                    "elapsed_seconds": elapsed,
                }
            )
            logger.error(
                "Failed [%s] (%s). Logged to %s",
                claimed.task_id,
                exc,
                failed_dir / "error.log",
            )
        finally:
            shutil.rmtree(task_workdir, ignore_errors=True)

    notify_title = f"digest-hub: {summary.succeeded}/{summary.total} succeeded"
    if summary.failed:
        notify_title += f", {summary.failed} failed"
    lines = [
        f"- [{r['status']}] {r['title']} ({r['task_type']})"
        for r in summary.results
    ]
    send_notification(
        cfg.notify,
        title=notify_title,
        message="\n".join(lines),
        details=summary.to_dict(),
    )

    return summary
