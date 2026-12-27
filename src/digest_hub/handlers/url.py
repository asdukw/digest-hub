"""URL handler for Bilibili / YouTube videos via yt-dlp + faster-whisper."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess
from typing import Any, Callable

from digest_hub.config import Config
from digest_hub.handlers.base import BaseHandler, DigestResult, Task
from digest_hub.handlers.whisper_utils import (
    WhisperTranscriber,
    render_transcript_markdown,
)
from digest_hub.state import utc_now_iso

logger = logging.getLogger(__name__)

CommandRunner = Callable[[list[str]], subprocess.CompletedProcess[str]]

AUDIO_CANDIDATE_EXTENSIONS = {".m4a", ".mp3", ".opus", ".ogg", ".wav", ".flac", ".webm", ".mp4", ".aac"}


def _default_command_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


class CookiesRequiredError(RuntimeError):
    """Raised when a URL task runs without a valid cookies.txt while required."""


class UrlHandler(BaseHandler):
    """Download audio & metadata via yt-dlp into local workdir, then transcribe."""

    def __init__(
        self,
        transcriber: WhisperTranscriber | None = None,
        command_runner: CommandRunner | None = None,
    ) -> None:
        self._transcriber = transcriber
        self._run = command_runner or _default_command_runner

    def _get_transcriber(self, config: Config) -> WhisperTranscriber:
        if self._transcriber is None:
            self._transcriber = WhisperTranscriber(config.whisper)
        return self._transcriber

    def _resolve_cookies_for_task(self, config: Config) -> Path | None:
        cookies_path = config.resolve_cookies_path()
        if config.ytdlp.require_cookies and cookies_path is None:
            raise CookiesRequiredError(config.missing_cookies_message())
        return cookies_path

    def _build_ytdlp_command(
        self,
        url: str,
        output_template: Path,
        config: Config,
        cookies_path: Path | None = None,
    ) -> list[str]:
        resolved_cookies = (
            cookies_path
            if cookies_path is not None
            else self._resolve_cookies_for_task(config)
        )
        cmd = [
            "yt-dlp",
            "--no-playlist",
            "--write-info-json",
            "-f",
            "bestaudio/best",
            "-x",
            "--audio-format",
            config.ytdlp.audio_format,
            "-o",
            str(output_template),
        ]
        if resolved_cookies is not None:
            cmd.extend(["--cookies", str(resolved_cookies)])
            logger.info("Using yt-dlp cookies file: %s", resolved_cookies)
        if config.ytdlp.extra_args:
            cmd.extend(str(a) for a in config.ytdlp.extra_args)
        cmd.append(url)
        return cmd

    def _find_downloaded_audio(self, task_workdir: Path) -> Path:
        candidates = [
            p
            for p in sorted(task_workdir.iterdir())
            if p.is_file()
            and not p.name.endswith(".json")
            and not p.name.endswith(".part")
            and p.suffix.lower() in AUDIO_CANDIDATE_EXTENSIONS
        ]
        if not candidates:
            raise RuntimeError(
                f"yt-dlp finished but no audio file was found in {task_workdir}"
            )
        return candidates[0]

    def _load_info_json(self, task_workdir: Path) -> dict[str, Any]:
        info_files = sorted(task_workdir.glob("*.info.json"))
        if not info_files:
            return {}
        try:
            data = json.loads(info_files[0].read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Failed to parse yt-dlp info.json: %s", exc)
            return {}

    def handle(
        self,
        task: Task,
        workdir: Path,
        outbox_dir: Path,
        config: Config,
    ) -> DigestResult:
        if not task.source_url:
            raise ValueError(f"URL task {task.task_id} is missing source_url.")

        # Validate cookies before doing any local work or invoking yt-dlp/Whisper.
        cookies_path = self._resolve_cookies_for_task(config)

        task_workdir = workdir / task.task_id
        task_workdir.mkdir(parents=True, exist_ok=True)
        output_template = task_workdir / "media.%(ext)s"

        cmd = self._build_ytdlp_command(
            task.source_url, output_template, config, cookies_path=cookies_path
        )
        logger.info("Downloading audio via yt-dlp for %s", task.source_url)
        proc = self._run(cmd)
        if proc.returncode != 0:
            raise RuntimeError(
                f"yt-dlp failed (exit {proc.returncode}) for {task.source_url}:\n"
                f"{proc.stderr or proc.stdout}"
            )

        info = self._load_info_json(task_workdir)
        audio_path = self._find_downloaded_audio(task_workdir)

        title = str(info.get("title") or task.title or task.source_url).strip()
        uploader = info.get("uploader") or info.get("channel")
        webpage_url = info.get("webpage_url") or task.source_url
        duration_seconds = info.get("duration")
        chapters = info.get("chapters") if isinstance(info.get("chapters"), list) else None

        transcriber = self._get_transcriber(config)
        transcription = transcriber.transcribe(audio_path)

        metadata: dict[str, Any] = {
            "type": "url",
            "source_url": webpage_url,
            "uploader": uploader,
            "extractor": info.get("extractor_key") or info.get("extractor"),
            "upload_date": info.get("upload_date"),
            "duration_seconds": duration_seconds or transcription.duration,
            "created_at": utc_now_iso(),
        }
        raw_md = render_transcript_markdown(
            title=title,
            metadata=metadata,
            transcription=transcription,
            chapters=chapters,
        )

        return DigestResult(
            raw_markdown=raw_md,
            title=title,
            source_type="url",
            prompt_kind="video",
            metadata={
                **metadata,
                "language": transcription.language,
                "segment_count": len(transcription.segments),
                "chapter_count": len(chapters) if chapters else 0,
            },
        )
