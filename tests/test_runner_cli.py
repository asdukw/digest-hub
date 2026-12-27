"""End-to-end mocked batch runner and CLI tests."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from digest_hub.cli import main as cli_main
from digest_hub.config import Config, load_config
from digest_hub.handlers.base import BaseHandler, DigestResult, Task, TaskType
from digest_hub.handlers.url import UrlHandler
from digest_hub.runner import run_batch
from digest_hub.state import init_workspace
from digest_hub.summarizer import Summarizer


class _StubPdfHandler(BaseHandler):
    def handle(
        self, task: Task, workdir: Path, outbox_dir: Path, config: Config
    ) -> DigestResult:
        assets_dir = outbox_dir / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        fig = assets_dir / "fig1.png"
        fig.write_bytes(b"png")
        return DigestResult(
            raw_markdown="---\ntype: pdf\n---\n\n# Paper\n\n![F](assets/fig1.png)\n",
            title=task.title,
            source_type="pdf",
            prompt_kind="paper",
            metadata={"pages": 10},
            assets=[fig],
        )


class _StubMediaHandler(BaseHandler):
    def handle(
        self, task: Task, workdir: Path, outbox_dir: Path, config: Config
    ) -> DigestResult:
        return DigestResult(
            raw_markdown="---\ntype: video\n---\n\n# Lecture\n\n[00:00] Welcome\n",
            title=task.title,
            source_type="video",
            prompt_kind="video",
            metadata={"duration": 60},
        )


class _FlakyUrlHandler(BaseHandler):
    def handle(
        self, task: Task, workdir: Path, outbox_dir: Path, config: Config
    ) -> DigestResult:
        if task.source_url and "fail" in task.source_url:
            raise RuntimeError("Simulated yt-dlp 403 error")
        return DigestResult(
            raw_markdown=f"---\ntype: url\n---\n\n# Video\n\n[00:00] From {task.source_url}\n",
            title="Good Video",
            source_type="url",
            prompt_kind="video",
            metadata={"source_url": task.source_url},
        )


def test_runner_mixed_batch_zero_key_and_failure_isolation(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    workdir = tmp_path / "scratch"

    (root / "inbox" / "paper1.pdf").write_bytes(b"%PDF")
    (root / "inbox" / "lec1.mp4").write_bytes(b"mp4")
    (root / "inbox" / "urls.txt").write_text(
        "# Batch links\nhttps://example.com/ok\nhttps://example.com/fail-video\n",
        encoding="utf-8",
    )

    cfg = load_config(drive_root=root, env={})
    handlers = {
        TaskType.PDF: _StubPdfHandler(),
        TaskType.MEDIA: _StubMediaHandler(),
        TaskType.URL: _FlakyUrlHandler(),
    }

    summary = run_batch(
        drive_root=root,
        workdir=workdir,
        config=cfg,
        handlers=handlers,
    )

    assert summary.total == 4
    assert summary.succeeded == 3
    assert summary.failed == 1

    # Zero-key mode: raw.md & meta.json exist, note.md is cleanly omitted
    outbox_dirs = sorted(p for p in (root / "outbox").iterdir() if p.is_dir())
    assert len(outbox_dirs) == 3
    for out_dir in outbox_dirs:
        assert (out_dir / "raw.md").is_file()
        assert not (out_dir / "note.md").exists()
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["raw_file"] == "raw.md"
        assert meta["note_file"] is None
        if meta["task_type"] == "pdf":
            assert (out_dir / "assets" / "fig1.png").is_file()

    # Failed URL isolated in failed/ with error.log & url.txt
    failed_dirs = sorted(p for p in (root / "failed").iterdir() if p.is_dir())
    assert len(failed_dirs) == 1
    assert "Simulated yt-dlp 403 error" in (failed_dirs[0] / "error.log").read_text(encoding="utf-8")
    assert (failed_dirs[0] / "url.txt").read_text(encoding="utf-8").strip() == "https://example.com/fail-video"

    # Done archive contains pdf, mp4, and urls.txt + report
    assert (root / "done" / "paper1.pdf").is_file()
    assert (root / "done" / "lec1.mp4").is_file()
    assert (root / "done" / "urls.txt").is_file()
    assert (root / "done" / "urls.txt.report.json").is_file()

    # Inbox and processing task dirs are clean
    assert list((root / "inbox").iterdir()) == []
    leftover_proc = [p for p in (root / "processing").iterdir() if p.name != "_manifests"]
    assert leftover_proc == []


def test_runner_generates_note_md_when_llm_key_present(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    (root / "inbox" / "paper1.pdf").write_bytes(b"%PDF")

    cfg = load_config(drive_root=root, env={"OPENAI_API_KEY": "sk-mock"})
    client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200, json={"choices": [{"message": {"content": "# Refined Study Note"}}]}
            )
        )
    )
    summarizer = Summarizer(cfg, client=client)

    summary = run_batch(
        drive_root=root,
        workdir=tmp_path / "work",
        config=cfg,
        handlers={TaskType.PDF: _StubPdfHandler()},
        summarizer=summarizer,
    )
    client.close()

    assert summary.succeeded == 1
    out_dir = next((root / "outbox").iterdir())
    assert (out_dir / "raw.md").is_file()
    assert (out_dir / "note.md").read_text(encoding="utf-8") == "# Refined Study Note\n"
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["note_file"] == "note.md"


def test_cli_init_inspect_json_and_dry_run(tmp_path: Path, capsys) -> None:
    root = tmp_path / "cli_drive"
    assert cli_main(["init", "--root", str(root)]) == 0
    assert (root / "inbox").is_dir()

    (root / "inbox" / "demo.pdf").write_bytes(b"%PDF")
    (root / "inbox" / "links.txt").write_text("https://youtu.be/xyz\n", encoding="utf-8")

    capsys.readouterr()
    assert cli_main(["inspect", "--root", str(root), "--json"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert data["total_tasks"] == 2
    assert data["needs_mineru"] is True
    assert data["needs_whisper"] is True
    assert data["needs_ytdlp"] is True
    assert data["cookies_path"] == str(root / "config" / "cookies.txt")
    assert data["cookies_valid"] is False
    assert data["require_cookies"] is True
    assert len(data["warnings"]) == 1
    assert "cookies.txt" in data["warnings"][0]

    # Once valid cookies.txt is provided, inspect reports cookies_valid=True and no warnings
    (root / "config" / "cookies.txt").write_text(
        "# Netscape HTTP Cookie File\n.bilibili.com\tTRUE\t/\tFALSE\t0\tSESSDATA\tabc\n",
        encoding="utf-8",
    )
    assert cli_main(["inspect", "--root", str(root), "--json"]) == 0
    data_valid = json.loads(capsys.readouterr().out)
    assert data_valid["cookies_valid"] is True
    assert data_valid["warnings"] == []

    assert cli_main(["run", "--root", str(root), "--dry-run", "--no-llm"]) == 0
    dry_out = capsys.readouterr().out
    assert "total=2" in dry_out
    assert "(dry-run)" in dry_out
    # Dry-run must leave inbox untouched
    assert (root / "inbox" / "demo.pdf").is_file()
    assert (root / "inbox" / "links.txt").is_file()


def test_runner_url_fails_without_cookies_while_local_media_and_pdf_succeed(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    workdir = tmp_path / "scratch"

    (root / "inbox" / "paper1.pdf").write_bytes(b"%PDF")
    (root / "inbox" / "lec1.mp4").write_bytes(b"mp4")
    (root / "inbox" / "bili.txt").write_text(
        "https://www.bilibili.com/video/BV1test\n",
        encoding="utf-8",
    )

    ytdlp_called = False

    def fail_if_called(cmd: list[str]):
        nonlocal ytdlp_called
        ytdlp_called = True
        raise AssertionError("yt-dlp should never be invoked when cookies.txt is missing")

    cfg = load_config(drive_root=root, env={})
    assert cfg.ytdlp.require_cookies is True
    assert not cfg.has_valid_cookies()

    summary = run_batch(
        drive_root=root,
        workdir=workdir,
        config=cfg,
        handlers={
            TaskType.PDF: _StubPdfHandler(),
            TaskType.MEDIA: _StubMediaHandler(),
            TaskType.URL: UrlHandler(command_runner=fail_if_called),
        },
    )

    assert not ytdlp_called
    assert summary.total == 3
    assert summary.succeeded == 2
    assert summary.failed == 1

    # Local PDF and media succeeded without cookies.txt
    outbox_types = {
        json.loads((d / "meta.json").read_text(encoding="utf-8"))["task_type"]
        for d in (root / "outbox").iterdir()
        if d.is_dir()
    }
    assert outbox_types == {"pdf", "media"}

    # URL task failed cleanly with actionable cookies.txt instructions
    failed_dirs = [d for d in (root / "failed").iterdir() if d.is_dir()]
    assert len(failed_dirs) == 1
    error_log = (failed_dirs[0] / "error.log").read_text(encoding="utf-8")
    assert "cookies.txt" in error_log
    assert "Netscape" in error_log
