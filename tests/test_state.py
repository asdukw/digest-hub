"""Tests for Drive directory state machine, task discovery, inspection, and recovery."""

from __future__ import annotations

import json
import os
from pathlib import Path
import time

from digest_hub.handlers.base import TaskType
from digest_hub.state import (
    WORKSPACE_DIRS,
    claim_task,
    complete_task,
    discover_tasks,
    fail_task,
    init_workspace,
    inspect_inbox,
    parse_url_list_file,
    recover_stale_tasks,
    resolve_outbox_dir,
)


def test_init_workspace_creates_layout_and_preserves_customizations(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    for rel in WORKSPACE_DIRS:
        assert (root / rel).is_dir()

    cfg_file = root / "config" / "config.yaml"
    assert cfg_file.is_file()
    assert (root / "config" / "cookies.txt.example").is_file()
    # Must NOT create a fake cookies.txt that would bypass validation
    assert not (root / "config" / "cookies.txt").exists()
    assert (root / "config" / "prompts" / "video.md").is_file()
    assert (root / "config" / "prompts" / "paper.md").is_file()
    assert (root / "config" / "prompts" / "default.md").is_file()

    # Re-running init must not overwrite user edits
    cfg_file.write_text("whisper:\n  model: small\n", encoding="utf-8")
    (root / "config" / "prompts" / "video.md").write_text("USER CUSTOM", encoding="utf-8")
    init_workspace(root)
    assert "small" in cfg_file.read_text(encoding="utf-8")
    assert (root / "config" / "prompts" / "video.md").read_text(encoding="utf-8") == "USER CUSTOM"


def test_discover_tasks_all_types_and_url_dedup(tmp_path: Path) -> None:
    root = init_workspace(tmp_path)
    inbox = root / "inbox"

    (inbox / "Attention Is All You Need.pdf").write_bytes(b"%PDF-1.4 demo")
    (inbox / "lecture_01.mp4").write_bytes(b"fake-video")
    (inbox / "podcast.m4a").write_bytes(b"fake-audio")
    (inbox / ".DS_Store").write_bytes(b"noise")
    (inbox / "notes.md").write_text("ignored unsupported ext", encoding="utf-8")

    (inbox / "watch_later.txt").write_text(
        "\n".join(
            [
                "# Bilibili & YouTube queue",
                "",
                "https://www.bilibili.com/video/BV1xx411c7mD",
                "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                "https://www.bilibili.com/video/BV1xx411c7mD",  # duplicate within file
                "not-a-url-line",
            ]
        ),
        encoding="utf-8",
    )
    (inbox / "shortcut.url").write_text(
        "[InternetShortcut]\nURL=https://www.youtube.com/watch?v=dQw4w9WgXcQ\n"
        "URL=https://www.youtube.com/watch?v=abc123XYZ\n",
        encoding="utf-8",
    )

    urls = parse_url_list_file(inbox / "watch_later.txt")
    assert urls == [
        "https://www.bilibili.com/video/BV1xx411c7mD",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    ]

    tasks = discover_tasks(root)
    by_type = {t: [x for x in tasks if x.task_type == t] for t in TaskType}
    assert len(by_type[TaskType.PDF]) == 1
    assert len(by_type[TaskType.MEDIA]) == 2
    # 3 unique URLs across both files (duplicate YouTube link deduplicated)
    assert len(by_type[TaskType.URL]) == 3


def test_inspect_inbox_capabilities_matrix(tmp_path: Path) -> None:
    # Empty inbox
    root_empty = init_workspace(tmp_path / "empty")
    info_empty = inspect_inbox(root_empty)
    assert info_empty["total_tasks"] == 0
    assert info_empty["needs_whisper"] is False
    assert info_empty["needs_ytdlp"] is False
    assert info_empty["needs_mineru"] is False
    assert info_empty["cookies_valid"] is False
    assert info_empty["cookies_path"] == str(root_empty / "config" / "cookies.txt")
    assert info_empty["require_cookies"] is True
    assert info_empty["warnings"] == []

    # PDF only (no cookies.txt -> still no warning)
    root_pdf = init_workspace(tmp_path / "pdf_only")
    (root_pdf / "inbox" / "paper.pdf").write_bytes(b"%PDF")
    info_pdf = inspect_inbox(root_pdf)
    assert info_pdf["total_tasks"] == 1
    assert info_pdf["needs_mineru"] is True
    assert info_pdf["needs_whisper"] is False
    assert info_pdf["needs_ytdlp"] is False
    assert info_pdf["cookies_valid"] is False
    assert info_pdf["warnings"] == []

    # Media only (no cookies.txt -> still no warning)
    root_media = init_workspace(tmp_path / "media_only")
    (root_media / "inbox" / "clip.mp4").write_bytes(b"mp4")
    info_media = inspect_inbox(root_media)
    assert info_media["total_tasks"] == 1
    assert info_media["needs_whisper"] is True
    assert info_media["needs_ytdlp"] is False
    assert info_media["needs_mineru"] is False
    assert info_media["cookies_valid"] is False
    assert info_media["warnings"] == []

    # URL only without cookies.txt -> cookies_valid=False and warning populated
    root_url = init_workspace(tmp_path / "url_only")
    (root_url / "inbox" / "links.txt").write_text("https://youtu.be/abc\n", encoding="utf-8")
    info_url = inspect_inbox(root_url)
    assert info_url["total_tasks"] == 1
    assert info_url["needs_whisper"] is True
    assert info_url["needs_ytdlp"] is True
    assert info_url["needs_mineru"] is False
    assert info_url["cookies_valid"] is False
    assert len(info_url["warnings"]) == 1
    assert "cookies.txt" in info_url["warnings"][0]

    # Comments-only cookies.txt is still invalid
    cookies_file = root_url / "config" / "cookies.txt"
    cookies_file.write_text("# Netscape HTTP Cookie File\n# empty\n", encoding="utf-8")
    info_url_comments = inspect_inbox(root_url)
    assert info_url_comments["cookies_valid"] is False
    assert len(info_url_comments["warnings"]) == 1

    # Valid cookies.txt clears warnings and sets cookies_valid=True
    cookies_file.write_text(
        "# Netscape HTTP Cookie File\n.bilibili.com\tTRUE\t/\tFALSE\t0\tSESSDATA\tok\n",
        encoding="utf-8",
    )
    info_url_valid = inspect_inbox(root_url)
    assert info_url_valid["cookies_valid"] is True
    assert info_url_valid["warnings"] == []


def test_recover_stale_processing_tasks(tmp_path: Path) -> None:
    root = init_workspace(tmp_path)
    pdf = root / "inbox" / "stale_paper.pdf"
    pdf.write_bytes(b"%PDF-stale")

    tasks = discover_tasks(root)
    assert len(tasks) == 1
    claimed, proc_dir = claim_task(root, tasks[0])
    assert not pdf.exists()
    assert (proc_dir / "stale_paper.pdf").is_file()

    # Fresh processing entry should NOT be recovered when threshold is 30 min
    assert recover_stale_tasks(root, stale_after_seconds=1800) == []
    assert (proc_dir / "stale_paper.pdf").is_file()

    # Backdate task.json claimed_at to simulate a crashed Colab session
    meta_file = proc_dir / "task.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    meta["claimed_at"] = "2020-01-01T00:00:00+00:00"
    meta_file.write_text(json.dumps(meta), encoding="utf-8")

    # Also drop a stale loose file directly in processing/
    loose = root / "processing" / "loose_audio.mp3"
    loose.write_bytes(b"mp3")
    old_time = time.time() - 7200
    os.utime(loose, (old_time, old_time))

    # inspect_inbox should report stale tasks and their needed dependencies
    info = inspect_inbox(root, stale_after_seconds=1800)
    assert info["stale_processing"] == 2
    assert info["needs_mineru"] is True
    assert info["needs_whisper"] is True

    recovered = recover_stale_tasks(root, stale_after_seconds=1800)
    assert len(recovered) == 2
    assert (root / "inbox" / "stale_paper.pdf").is_file()
    assert (root / "inbox" / "loose_audio.mp3").is_file()
    assert not proc_dir.exists()


def test_outbox_idempotent_slug_and_collision_disambiguation(tmp_path: Path) -> None:
    root = init_workspace(tmp_path)
    (root / "inbox" / "report.pdf").write_bytes(b"version-1")
    task1 = discover_tasks(root)[0]

    dir1 = resolve_outbox_dir(root, task1, date_prefix="2026-12-27")
    (dir1 / "meta.json").write_text(
        json.dumps({"fingerprint": task1.fingerprint}), encoding="utf-8"
    )

    # Same fingerprint reuses the exact directory idempotently
    dir1_again = resolve_outbox_dir(root, task1, date_prefix="2026-12-27")
    assert dir1_again == dir1

    # Different file with same name gets disambiguated without clobbering
    (root / "inbox" / "report.pdf").write_bytes(b"version-2-longer-content")
    task2 = discover_tasks(root)[0]
    assert task2.fingerprint != task1.fingerprint
    dir2 = resolve_outbox_dir(root, task2, date_prefix="2026-12-27")
    assert dir2 != dir1
    assert dir2.name.startswith("2026-12-27_report-")


def test_url_manifest_failure_isolation_and_completion_archive(tmp_path: Path) -> None:
    root = init_workspace(tmp_path)
    manifest = root / "inbox" / "batch.txt"
    manifest.write_text(
        "https://example.com/ok-1\nhttps://example.com/bad-2\nhttps://example.com/ok-3\n",
        encoding="utf-8",
    )

    tasks = discover_tasks(root)
    assert len(tasks) == 3

    # Task 1 succeeds -> manifest stays in inbox because 2 remain
    t1, p1 = claim_task(root, tasks[0])
    complete_task(root, t1, p1)
    assert manifest.is_file()

    # Simulate disconnect: rediscovering should skip already-completed URL 1!
    remaining = discover_tasks(root)
    assert [t.source_url for t in remaining] == [
        "https://example.com/bad-2",
        "https://example.com/ok-3",
    ]

    # Task 2 fails -> error.log + url.txt in failed/, manifest still has task 3
    t2, p2 = claim_task(root, remaining[0])
    failed_dir = fail_task(root, t2, p2, "Traceback: network timeout")
    assert (failed_dir / "error.log").is_file()
    assert "network timeout" in (failed_dir / "error.log").read_text(encoding="utf-8")
    assert (failed_dir / "url.txt").read_text(encoding="utf-8").strip() == "https://example.com/bad-2"
    assert manifest.is_file()

    # Task 3 succeeds -> all URLs settled -> manifest moves to done/ with .report.json
    t3, p3 = claim_task(root, remaining[1])
    complete_task(root, t3, p3)
    assert not manifest.exists()
    archived = root / "done" / "batch.txt"
    assert archived.is_file()
    report = json.loads((root / "done" / "batch.txt.report.json").read_text(encoding="utf-8"))
    assert report["completed"] == ["https://example.com/ok-1", "https://example.com/ok-3"]
    assert report["failed"] == ["https://example.com/bad-2"]
