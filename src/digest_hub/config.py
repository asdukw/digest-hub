"""Configuration loading and defaults for digest-hub."""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import resources
import os
from pathlib import Path
from typing import Any, Mapping

import yaml

DEFAULT_CONFIG_YAML = """\
# digest-hub configuration
# Environment variables (and Colab Secrets) override values defined here.

whisper:
  model: large-v3-turbo
  device: auto           # auto | cuda | cpu
  compute_type: auto     # auto | float16 | int8 | int8_float16 | float32
  language: null         # null for auto-detect, or e.g. zh / en
  beam_size: 5
  vad_filter: true

mineru:
  backend: pipeline      # pipeline | vlm-transformers | vlm-sglang-engine (per MinerU version)
  method: auto           # auto | txt | ocr
  lang: null             # null for default, or e.g. ch / en
  extra_args: []

ytdlp:
  cookies_file: config/cookies.txt
  audio_format: m4a
  extra_args: []

llm:
  # Works cleanly with zero API keys: when no matching key is set,
  # note.md is skipped and raw.md is still produced without errors.
  enabled: true
  provider: auto         # auto | gemini | openai
  model: null            # null uses provider default (gemini-2.5-flash / gpt-4o-mini)
  openai_base_url: https://api.openai.com/v1
  max_chars_per_call: 24000
  temperature: 0.2
  timeout_seconds: 120.0

notify:
  webhook_url: null      # Or set NOTIFY_WEBHOOK env var / Colab Secret
  style: auto            # auto | json | bark
  timeout_seconds: 15.0

pipeline:
  stale_processing_minutes: 30.0
  keep_source_in_done: true
"""


@dataclass
class WhisperConfig:
    model: str = "large-v3-turbo"
    device: str = "auto"
    compute_type: str = "auto"
    language: str | None = None
    beam_size: int = 5
    vad_filter: bool = True


@dataclass
class MineruConfig:
    backend: str = "pipeline"
    method: str = "auto"
    lang: str | None = None
    extra_args: list[str] = field(default_factory=list)


@dataclass
class YtdlpConfig:
    cookies_file: str = "config/cookies.txt"
    audio_format: str = "m4a"
    extra_args: list[str] = field(default_factory=list)


@dataclass
class LLMConfig:
    enabled: bool = True
    provider: str = "auto"
    model: str | None = None
    gemini_api_key: str | None = None
    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    max_chars_per_call: int = 24000
    temperature: float = 0.2
    timeout_seconds: float = 120.0


@dataclass
class NotifyConfig:
    webhook_url: str | None = None
    style: str = "auto"
    timeout_seconds: float = 15.0


@dataclass
class PipelineConfig:
    stale_processing_minutes: float = 30.0
    keep_source_in_done: bool = True


@dataclass
class Config:
    whisper: WhisperConfig = field(default_factory=WhisperConfig)
    mineru: MineruConfig = field(default_factory=MineruConfig)
    ytdlp: YtdlpConfig = field(default_factory=YtdlpConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    notify: NotifyConfig = field(default_factory=NotifyConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    drive_root: Path | None = None

    def resolve_cookies_path(self) -> Path | None:
        """Return the cookies.txt path if it exists and is non-empty."""
        if not self.ytdlp.cookies_file:
            return None
        candidate = Path(self.ytdlp.cookies_file)
        if not candidate.is_absolute() and self.drive_root is not None:
            candidate = self.drive_root / candidate
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
        return None


def _parse_bool(value: str | bool | None, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    lowered = value.strip().lower()
    if lowered in {"1", "true", "yes", "y", "on"}:
        return True
    if lowered in {"0", "false", "no", "n", "off"}:
        return False
    return default


def _non_empty(value: str | None) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def _merge_section(target: Any, data: Mapping[str, Any] | None) -> None:
    if not isinstance(data, Mapping):
        return
    for key, val in data.items():
        if hasattr(target, key):
            setattr(target, key, val)


def load_config(
    drive_root: Path | str | None = None,
    config_path: Path | str | None = None,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Load configuration from YAML (if present) and overlay environment variables."""
    root_path = Path(drive_root) if drive_root is not None else None
    cfg = Config(drive_root=root_path)

    yaml_path: Path | None = None
    if config_path is not None:
        yaml_path = Path(config_path)
    elif root_path is not None:
        yaml_path = root_path / "config" / "config.yaml"

    if yaml_path is not None and yaml_path.is_file():
        raw_text = yaml_path.read_text(encoding="utf-8")
        loaded = yaml.safe_load(raw_text)
        if isinstance(loaded, Mapping):
            _merge_section(cfg.whisper, loaded.get("whisper"))
            _merge_section(cfg.mineru, loaded.get("mineru"))
            _merge_section(cfg.ytdlp, loaded.get("ytdlp"))
            _merge_section(cfg.llm, loaded.get("llm"))
            _merge_section(cfg.notify, loaded.get("notify"))
            _merge_section(cfg.pipeline, loaded.get("pipeline"))

    env_map = os.environ if env is None else env

    # Whisper env overrides
    if val := _non_empty(env_map.get("WHISPER_MODEL")):
        cfg.whisper.model = val
    if val := _non_empty(env_map.get("WHISPER_DEVICE")):
        cfg.whisper.device = val
    if val := _non_empty(env_map.get("WHISPER_COMPUTE_TYPE")):
        cfg.whisper.compute_type = val
    if val := _non_empty(env_map.get("WHISPER_LANGUAGE")):
        cfg.whisper.language = val

    # MinerU env overrides
    if val := _non_empty(env_map.get("MINERU_BACKEND")):
        cfg.mineru.backend = val
    if val := _non_empty(env_map.get("MINERU_METHOD")):
        cfg.mineru.method = val
    if val := _non_empty(env_map.get("MINERU_LANG")):
        cfg.mineru.lang = val

    # yt-dlp env overrides
    if val := _non_empty(env_map.get("YTDLP_COOKIES")):
        cfg.ytdlp.cookies_file = val

    # LLM env overrides
    if "LLM_ENABLED" in env_map and _non_empty(env_map.get("LLM_ENABLED")) is not None:
        cfg.llm.enabled = _parse_bool(env_map.get("LLM_ENABLED"), cfg.llm.enabled)
    if val := _non_empty(env_map.get("LLM_PROVIDER")):
        cfg.llm.provider = val.lower()
    if val := _non_empty(env_map.get("LLM_MODEL")):
        cfg.llm.model = val
    if val := _non_empty(env_map.get("GEMINI_API_KEY")):
        cfg.llm.gemini_api_key = val
    if val := _non_empty(env_map.get("OPENAI_API_KEY")):
        cfg.llm.openai_api_key = val
    if val := _non_empty(env_map.get("OPENAI_BASE_URL")):
        cfg.llm.openai_base_url = val
    if val := _non_empty(env_map.get("LLM_MAX_CHARS")):
        try:
            cfg.llm.max_chars_per_call = int(val)
        except ValueError:
            pass

    # Notify env overrides
    if val := _non_empty(env_map.get("NOTIFY_WEBHOOK")):
        cfg.notify.webhook_url = val
    if val := _non_empty(env_map.get("NOTIFY_STYLE")):
        cfg.notify.style = val.lower()

    # Coerce numeric / boolean fields in case YAML supplied strings
    cfg.whisper.beam_size = int(cfg.whisper.beam_size)
    cfg.whisper.vad_filter = _parse_bool(cfg.whisper.vad_filter, True)
    cfg.llm.enabled = _parse_bool(cfg.llm.enabled, True)
    cfg.llm.max_chars_per_call = int(cfg.llm.max_chars_per_call)
    cfg.llm.temperature = float(cfg.llm.temperature)
    cfg.llm.timeout_seconds = float(cfg.llm.timeout_seconds)
    cfg.notify.timeout_seconds = float(cfg.notify.timeout_seconds)
    cfg.pipeline.stale_processing_minutes = float(cfg.pipeline.stale_processing_minutes)
    cfg.pipeline.keep_source_in_done = _parse_bool(cfg.pipeline.keep_source_in_done, True)

    return cfg


BUILTIN_PROMPT_NAMES = ("video.md", "paper.md", "default.md")


def load_builtin_prompts() -> dict[str, str]:
    """Return built-in prompt templates keyed by filename (e.g. 'video.md')."""
    found: dict[str, str] = {}

    # 1. Packaged wheel location (digest_hub/prompts)
    try:
        pkg_prompts = resources.files("digest_hub").joinpath("prompts")
        for name in BUILTIN_PROMPT_NAMES:
            candidate = pkg_prompts.joinpath(name)
            if candidate.is_file():
                found[name] = candidate.read_text(encoding="utf-8")
    except Exception:
        pass

    # 2. Editable / source-tree fallback (<repo_root>/prompts)
    repo_prompts = Path(__file__).resolve().parents[2] / "prompts"
    if repo_prompts.is_dir():
        for name in BUILTIN_PROMPT_NAMES:
            if name not in found:
                candidate_path = repo_prompts / name
                if candidate_path.is_file():
                    found[name] = candidate_path.read_text(encoding="utf-8")

    return found


def resolve_prompt_template(kind: str, drive_root: Path | None = None) -> str:
    """Resolve a prompt template from Drive overrides or built-in prompts."""
    normalized = (kind or "default").strip().lower()
    candidates = [f"{normalized}.md"]
    if normalized != "default":
        candidates.append("default.md")

    if drive_root is not None:
        prompts_dir = Path(drive_root) / "config" / "prompts"
        for filename in candidates:
            override = prompts_dir / filename
            if override.is_file():
                text = override.read_text(encoding="utf-8").strip()
                if text:
                    return text

    builtin = load_builtin_prompts()
    for filename in candidates:
        if filename in builtin and builtin[filename].strip():
            return builtin[filename].strip()

    return (
        "You are an expert note-taker. Organize the following content into a clear, "
        "well-structured Markdown study note preserving key facts, structure, and details."
    )

