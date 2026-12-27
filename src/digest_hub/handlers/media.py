"""Local video and audio handler via ffmpeg + faster-whisper."""

from __future__ import annotations

import logging
from pathlib import Path
import shutil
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

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm"}
AUDIO_EXTENSIONS = {".mp3", ".m4a", ".wav", ".flac", ".ogg"}


def _default_command_runner(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


class MediaHandler(BaseHandler):
    """Copy local video/audio to local workdir, normalize via ffmpeg, and transcribe."""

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

    def _prepare_audio(self, local_input: Path, task_workdir: Path) -> Path:
        """Extract/normalize mono 16kHz WAV via ffmpeg when needed."""
        normalized_wav = task_workdir / "normalized_16k.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(local_input),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(normalized_wav),
        ]
        try:
            proc = self._run(cmd)
        except FileNotFoundError as exc:
            if local_input.suffix.lower() in AUDIO_EXTENSIONS:
                logger.warning(
                    "ffmpeg not found; transcribing audio file directly: %s",
                    local_input.name,
                )
                return local_input
            raise RuntimeError(
                "ffmpeg is required to extract audio from video files but was not found on PATH."
            ) from exc

        if proc.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed (exit {proc.returncode}) for {local_input.name}:\n"
                f"{proc.stderr or proc.stdout}"
            )
        if not normalized_wav.is_file():
            raise RuntimeError(f"ffmpeg completed without producing {normalized_wav}")
        return normalized_wav

    def handle(
        self,
        task: Task,
        workdir: Path,
        outbox_dir: Path,
        config: Config,
    ) -> DigestResult:
        if task.source_path is None or not task.source_path.is_file():
            raise FileNotFoundError(f"Media source file not found: {task.source_path}")

        task_workdir = workdir / task.task_id
        task_workdir.mkdir(parents=True, exist_ok=True)

        # Stage locally for fast I/O instead of streaming repeatedly over Google Drive
        local_source = task_workdir / task.source_path.name
        shutil.copy2(task.source_path, local_source)

        audio_path = self._prepare_audio(local_source, task_workdir)
        transcriber = self._get_transcriber(config)
        transcription = transcriber.transcribe(audio_path)

        is_video = local_source.suffix.lower() in VIDEO_EXTENSIONS
        source_type = "video" if is_video else "audio"
        title = task.title or local_source.stem

        metadata: dict[str, Any] = {
            "type": source_type,
            "source_file": task.source_path.name,
            "duration_seconds": transcription.duration,
            "created_at": utc_now_iso(),
        }
        raw_md = render_transcript_markdown(
            title=title,
            metadata=metadata,
            transcription=transcription,
        )

        return DigestResult(
            raw_markdown=raw_md,
            title=title,
            source_type=source_type,
            prompt_kind="video",
            metadata={
                **metadata,
                "language": transcription.language,
                "segment_count": len(transcription.segments),
            },
        )
