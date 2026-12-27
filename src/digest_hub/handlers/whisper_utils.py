"""Shared faster-whisper transcription utilities and Markdown transcript rendering."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any, Callable

from digest_hub.config import WhisperConfig
from digest_hub.handlers.base import format_yaml_frontmatter

logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    segments: list[TranscriptSegment]
    language: str
    language_probability: float
    duration: float
    device: str
    compute_type: str
    model: str


def format_timestamp(seconds: float) -> str:
    """Format seconds as [MM:SS] or [HH:MM:SS] when >= 1 hour."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"[{hours:02d}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def format_duration_hms(seconds: float | None) -> str | None:
    if seconds is None:
        return None
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def detect_cuda_available() -> bool:
    """Detect whether a CUDA GPU is available without requiring torch."""
    try:
        import ctranslate2  # type: ignore[import-not-found]

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except Exception:
        pass

    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_device_and_compute(
    device: str = "auto",
    compute_type: str = "auto",
    cuda_available: bool | None = None,
) -> tuple[str, str]:
    """Resolve effective (device, compute_type) with CUDA/float16 -> CPU/int8 fallback."""
    dev = (device or "auto").strip().lower()
    comp = (compute_type or "auto").strip().lower()

    if dev == "auto":
        has_cuda = detect_cuda_available() if cuda_available is None else cuda_available
        dev = "cuda" if has_cuda else "cpu"

    if comp == "auto":
        comp = "float16" if dev == "cuda" else "int8"

    return dev, comp


def _default_model_factory(model_size: str, device: str, compute_type: str) -> Any:
    try:
        from faster_whisper import WhisperModel  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Install media dependencies with: "
            "`pip install digest-hub[media]` or `uv pip install faster-whisper`."
        ) from exc
    return WhisperModel(model_size, device=device, compute_type=compute_type)


class WhisperTranscriber:
    """Lazy-loading, reusable faster-whisper transcriber with CPU fallback."""

    def __init__(
        self,
        config: WhisperConfig,
        model_factory: Callable[[str, str, str], Any] | None = None,
        cuda_available: bool | None = None,
    ) -> None:
        self.config = config
        self._model_factory = model_factory or _default_model_factory
        self._cuda_available = cuda_available
        self._model: Any = None
        self._device: str = "cpu"
        self._compute_type: str = "int8"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model

        device, compute_type = resolve_device_and_compute(
            self.config.device,
            self.config.compute_type,
            cuda_available=self._cuda_available,
        )
        try:
            logger.info(
                "Loading faster-whisper model '%s' on device=%s compute_type=%s",
                self.config.model,
                device,
                compute_type,
            )
            self._model = self._model_factory(self.config.model, device, compute_type)
            self._device = device
            self._compute_type = compute_type
            return self._model
        except Exception as exc:
            if device == "cuda" and self.config.device.lower() == "auto":
                logger.warning(
                    "CUDA Whisper init failed (%s); falling back to CPU/int8.",
                    exc,
                )
                self._model = self._model_factory(self.config.model, "cpu", "int8")
                self._device = "cpu"
                self._compute_type = "int8"
                return self._model
            raise

    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        """Transcribe an audio file and return structured timestamped segments."""
        model = self._ensure_model()
        kwargs: dict[str, Any] = {
            "beam_size": self.config.beam_size,
            "vad_filter": self.config.vad_filter,
        }
        if self.config.language:
            kwargs["language"] = self.config.language

        raw_segments, info = model.transcribe(str(audio_path), **kwargs)
        segments: list[TranscriptSegment] = []
        for seg in raw_segments:
            text = (getattr(seg, "text", "") or "").strip()
            if not text:
                continue
            segments.append(
                TranscriptSegment(
                    start=float(getattr(seg, "start", 0.0)),
                    end=float(getattr(seg, "end", 0.0)),
                    text=text,
                )
            )

        language = str(getattr(info, "language", None) or self.config.language or "unknown")
        language_prob = float(getattr(info, "language_probability", 0.0) or 0.0)
        duration = float(getattr(info, "duration", 0.0) or 0.0)
        if duration == 0.0 and segments:
            duration = segments[-1].end

        return TranscriptionResult(
            segments=segments,
            language=language,
            language_probability=round(language_prob, 4),
            duration=round(duration, 2),
            device=self._device,
            compute_type=self._compute_type,
            model=self.config.model,
        )


def render_transcript_markdown(
    title: str,
    metadata: dict[str, Any],
    transcription: TranscriptionResult,
    chapters: list[dict[str, Any]] | None = None,
) -> str:
    """Render YAML frontmatter, optional chapters, and timestamped transcript Markdown."""
    frontmatter_data: dict[str, Any] = {
        "title": title,
        **metadata,
        "language": transcription.language,
        "duration": format_duration_hms(metadata.get("duration_seconds") or transcription.duration),
        "whisper_model": transcription.model,
        "whisper_device": transcription.device,
    }
    parts: list[str] = [
        format_yaml_frontmatter(frontmatter_data).rstrip(),
        "",
        f"# {title}",
        "",
    ]

    if chapters:
        parts.append("## Chapters")
        parts.append("")
        for ch in chapters:
            ch_start = format_timestamp(float(ch.get("start_time", 0.0) or 0.0))
            ch_title = str(ch.get("title") or "Untitled").strip()
            parts.append(f"- {ch_start} {ch_title}")
        parts.append("")

    parts.append("## Transcript")
    parts.append("")
    if transcription.segments:
        for seg in transcription.segments:
            ts = format_timestamp(seg.start)
            parts.append(f"{ts} {seg.text}")
    else:
        parts.append("_No speech segments detected._")

    return "\n".join(parts).rstrip() + "\n"
