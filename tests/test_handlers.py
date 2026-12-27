"""Tests for Whisper utilities and URL, Media, and PDF handlers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
from typing import Any

import pytest

from digest_hub.config import WhisperConfig, load_config
from digest_hub.handlers.base import Task, TaskType
from digest_hub.handlers.media import MediaHandler
from digest_hub.handlers.pdf import PdfHandler
from digest_hub.handlers.url import CookiesRequiredError, UrlHandler
from digest_hub.handlers.whisper_utils import (
    WhisperTranscriber,
    format_timestamp,
    resolve_device_and_compute,
)
from digest_hub.state import init_workspace


@dataclass
class _FakeSeg:
    start: float
    end: float
    text: str


@dataclass
class _FakeInfo:
    language: str = "zh"
    language_probability: float = 0.98
    duration: float = 125.0


class _FakeWhisperModel:
    def __init__(self, segments: list[_FakeSeg] | None = None) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._segments = segments or [
            _FakeSeg(0.0, 5.2, "大家好，欢迎来到机器学习课程。"),
            _FakeSeg(65.0, 72.4, "今天我们讨论注意力机制。"),
            _FakeSeg(3661.0, 3670.0, "最后一个小时的总结。"),
        ]

    def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[list[_FakeSeg], _FakeInfo]:
        self.calls.append((audio_path, kwargs))
        return self._segments, _FakeInfo()


def test_whisper_timestamp_and_device_fallback(tmp_path: Path) -> None:
    assert format_timestamp(0) == "[00:00]"
    assert format_timestamp(65.9) == "[01:05]"
    assert format_timestamp(3661) == "[01:01:01]"

    assert resolve_device_and_compute("auto", "auto", cuda_available=True) == ("cuda", "float16")
    assert resolve_device_and_compute("auto", "auto", cuda_available=False) == ("cpu", "int8")

    attempts: list[tuple[str, str, str]] = []
    fake_model = _FakeWhisperModel()

    def flaky_factory(model_size: str, device: str, compute_type: str) -> Any:
        attempts.append((model_size, device, compute_type))
        if device == "cuda":
            raise RuntimeError("CUDA driver unavailable")
        return fake_model

    transcriber = WhisperTranscriber(
        WhisperConfig(model="large-v3-turbo", device="auto", compute_type="auto"),
        model_factory=flaky_factory,
        cuda_available=True,
    )
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"RIFF")

    res = transcriber.transcribe(audio)
    assert attempts == [
        ("large-v3-turbo", "cuda", "float16"),
        ("large-v3-turbo", "cpu", "int8"),
    ]
    assert res.device == "cpu"
    assert res.compute_type == "int8"
    assert len(res.segments) == 3

    # Second call reuses cached model without re-initializing
    transcriber.transcribe(audio)
    assert len(attempts) == 2


def test_url_handler_cookies_workdir_and_chapters(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    workdir = tmp_path / "local_work"
    outbox_dir = root / "outbox" / "2026-12-27_bili"
    outbox_dir.mkdir(parents=True)

    cookies = root / "config" / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n.bilibili.com\tTRUE\t/\n", encoding="utf-8")
    cfg = load_config(drive_root=root, env={})

    recorded_cmds: list[list[str]] = []

    def fake_ytdlp(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        out_idx = cmd.index("-o") + 1
        template = Path(cmd[out_idx])
        target_dir = template.parent
        # Verify download targets local workdir, NOT Google Drive root
        assert str(workdir) in str(target_dir)
        assert str(root) not in str(target_dir)

        (target_dir / "media.m4a").write_bytes(b"fake-m4a-bytes")
        (target_dir / "media.info.json").write_text(
            json.dumps(
                {
                    "title": "Transformer 详解",
                    "uploader": "CS Lecture",
                    "webpage_url": "https://www.bilibili.com/video/BV1test",
                    "duration": 3700,
                    "extractor_key": "BiliBili",
                    "chapters": [
                        {"start_time": 0, "title": "Intro"},
                        {"start_time": 65, "title": "Self-Attention"},
                    ],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    fake_model = _FakeWhisperModel()
    transcriber = WhisperTranscriber(
        cfg.whisper,
        model_factory=lambda m, d, c: fake_model,
        cuda_available=False,
    )
    handler = UrlHandler(transcriber=transcriber, command_runner=fake_ytdlp)

    task = Task(
        task_id="url-bili-1234",
        task_type=TaskType.URL,
        slug="bili-1234",
        title="https://www.bilibili.com/video/BV1test",
        fingerprint="abcdef123456",
        source_url="https://www.bilibili.com/video/BV1test",
    )
    result = handler.handle(task, workdir, outbox_dir, cfg)

    assert len(recorded_cmds) == 1
    assert "--cookies" in recorded_cmds[0]
    assert str(cookies) in recorded_cmds[0]
    assert result.prompt_kind == "video"
    assert result.title == "Transformer 详解"
    assert result.raw_markdown.startswith("---\n")
    assert "uploader: CS Lecture" in result.raw_markdown
    assert "## Chapters" in result.raw_markdown
    assert "- [01:05] Self-Attention" in result.raw_markdown
    assert "[00:00] 大家好，欢迎来到机器学习课程。" in result.raw_markdown
    assert "[01:01:01] 最后一个小时的总结。" in result.raw_markdown


def test_url_handler_fails_fast_when_cookies_missing_or_empty(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    workdir = tmp_path / "local_work"
    outbox_dir = root / "outbox" / "2026-12-27_bili"
    outbox_dir.mkdir(parents=True)

    cfg = load_config(drive_root=root, env={})
    assert cfg.ytdlp.require_cookies is True
    assert not cfg.has_valid_cookies()

    called = False

    def should_not_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal called
        called = True
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    handler = UrlHandler(command_runner=should_not_run)
    task = Task(
        task_id="url-bili-missing",
        task_type=TaskType.URL,
        slug="bili-missing",
        title="https://www.bilibili.com/video/BV1missing",
        fingerprint="123456abcdef",
        source_url="https://www.bilibili.com/video/BV1missing",
    )

    # 1. Missing cookies.txt
    with pytest.raises(CookiesRequiredError) as exc_info:
        handler.handle(task, workdir, outbox_dir, cfg)
    assert not called
    assert "cookies.txt" in str(exc_info.value)
    assert "Netscape" in str(exc_info.value)

    # 2. Empty / comments-only cookies.txt
    cookies = root / "config" / "cookies.txt"
    cookies.write_text("# Netscape HTTP Cookie File\n# only comments\n\n", encoding="utf-8")
    with pytest.raises(CookiesRequiredError) as exc_empty:
        handler.handle(task, workdir, outbox_dir, cfg)
    assert not called
    assert "empty or contains only comments" in str(exc_empty.value)


def test_url_handler_allows_bypass_when_require_cookies_false(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    workdir = tmp_path / "local_work"
    outbox_dir = root / "outbox" / "2026-12-27_yt"
    outbox_dir.mkdir(parents=True)

    cfg = load_config(drive_root=root, env={"YTDLP_REQUIRE_COOKIES": "false"})
    recorded_cmds: list[list[str]] = []

    def fake_ytdlp(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        target_dir = Path(cmd[cmd.index("-o") + 1]).parent
        (target_dir / "media.m4a").write_bytes(b"fake-m4a")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    fake_model = _FakeWhisperModel()
    transcriber = WhisperTranscriber(
        cfg.whisper, model_factory=lambda m, d, c: fake_model, cuda_available=False
    )
    handler = UrlHandler(transcriber=transcriber, command_runner=fake_ytdlp)
    task = Task(
        task_id="url-yt-bypass",
        task_type=TaskType.URL,
        slug="yt-bypass",
        title="https://youtu.be/bypass",
        fingerprint="998877665544",
        source_url="https://youtu.be/bypass",
    )

    res = handler.handle(task, workdir, outbox_dir, cfg)
    assert len(recorded_cmds) == 1
    assert "--cookies" not in recorded_cmds[0]
    assert res.source_type == "url"


def test_media_handler_stages_locally_and_runs_ffmpeg(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    workdir = tmp_path / "local_work"
    outbox_dir = root / "outbox" / "2026-12-27_lecture"
    outbox_dir.mkdir(parents=True)

    source_video = root / "processing" / "media-lec" / "week02.mp4"
    source_video.parent.mkdir(parents=True)
    source_video.write_bytes(b"fake-mp4-data")

    cfg = load_config(drive_root=root, env={})
    assert not cfg.has_valid_cookies()
    recorded_cmds: list[list[str]] = []

    def fake_ffmpeg(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        in_path = Path(cmd[cmd.index("-i") + 1])
        out_path = Path(cmd[-1])
        # Input must be the local staged copy, not the Drive file directly
        assert str(workdir) in str(in_path)
        assert in_path.is_file()
        assert "-ac" in cmd and "1" in cmd
        assert "-ar" in cmd and "16000" in cmd
        out_path.write_bytes(b"RIFF-16k-mono")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    fake_model = _FakeWhisperModel()
    transcriber = WhisperTranscriber(
        cfg.whisper,
        model_factory=lambda m, d, c: fake_model,
        cuda_available=False,
    )
    handler = MediaHandler(transcriber=transcriber, command_runner=fake_ffmpeg)
    task = Task(
        task_id="media-lec",
        task_type=TaskType.MEDIA,
        slug="week02",
        title="week02",
        fingerprint="112233445566",
        source_path=source_video,
    )
    result = handler.handle(task, workdir, outbox_dir, cfg)

    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][0] == "ffmpeg"
    assert result.source_type == "video"
    assert result.prompt_kind == "video"
    assert "source_file: week02.mp4" in result.raw_markdown
    assert "[01:05] 今天我们讨论注意力机制。" in result.raw_markdown


def test_pdf_handler_mineru_assets_and_relative_link_rewrite(tmp_path: Path) -> None:
    root = init_workspace(tmp_path / "drive")
    workdir = tmp_path / "local_work"
    outbox_dir = root / "outbox" / "2026-12-27_paper"
    outbox_dir.mkdir(parents=True)

    source_pdf = root / "processing" / "pdf-paper" / "paper.pdf"
    source_pdf.parent.mkdir(parents=True)
    source_pdf.write_bytes(b"%PDF-1.7 mock")

    cfg = load_config(drive_root=root, env={"MINERU_BACKEND": "pipeline"})
    assert not cfg.has_valid_cookies()
    recorded_cmds: list[list[str]] = []

    def fake_mineru(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        recorded_cmds.append(cmd)
        in_pdf = Path(cmd[cmd.index("-p") + 1])
        out_root = Path(cmd[cmd.index("-o") + 1])
        assert str(workdir) in str(in_pdf)
        assert in_pdf.is_file()

        nested = out_root / "paper" / "auto"
        img_dir = nested / "images"
        img_dir.mkdir(parents=True)
        (img_dir / "fig1.png").write_bytes(b"\x89PNG-fig1")
        (img_dir / "fig2.jpg").write_bytes(b"\xff\xd8-fig2")
        (img_dir / "extra_fig.png").write_bytes(b"\x89PNG-extra")

        (nested / "paper.md").write_text(
            "# Sample Paper\n\n"
            "![Architecture](images/fig1.png)\n\n"
            '<img src="./images/fig2.jpg" alt="Results">\n\n'
            "![External](https://example.com/logo.png)\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, stdout="done", stderr="")

    handler = PdfHandler(command_runner=fake_mineru)
    task = Task(
        task_id="pdf-paper",
        task_type=TaskType.PDF,
        slug="paper",
        title="paper",
        fingerprint="ffeeddccbbaa",
        source_path=source_pdf,
    )
    result = handler.handle(task, workdir, outbox_dir, cfg)

    assert len(recorded_cmds) == 1
    assert recorded_cmds[0][0] == "mineru"
    assert "-b" in recorded_cmds[0] and "pipeline" in recorded_cmds[0]
    assert result.prompt_kind == "paper"
    assert result.raw_markdown.startswith("---\n")
    assert "type: pdf" in result.raw_markdown
    assert "![Architecture](assets/fig1.png)" in result.raw_markdown
    assert '<img src="assets/fig2.jpg" alt="Results">' in result.raw_markdown
    assert "![External](https://example.com/logo.png)" in result.raw_markdown

    assert (outbox_dir / "assets" / "fig1.png").is_file()
    assert (outbox_dir / "assets" / "fig2.jpg").is_file()
    assert (outbox_dir / "assets" / "extra_fig.png").is_file()
    assert len(result.assets) == 3
