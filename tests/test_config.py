"""Tests for configuration loading, environment overrides, and prompt resolution."""

from __future__ import annotations

from pathlib import Path

from digest_hub.config import load_config, resolve_prompt_template


def test_load_config_defaults_without_files_or_env(tmp_path: Path) -> None:
    cfg = load_config(drive_root=tmp_path, env={})
    assert cfg.whisper.model == "large-v3-turbo"
    assert cfg.whisper.vad_filter is True
    assert cfg.whisper.device == "auto"
    assert cfg.whisper.compute_type == "auto"
    assert cfg.mineru.backend == "pipeline"
    assert cfg.llm.enabled is True
    assert cfg.llm.gemini_api_key is None
    assert cfg.llm.openai_api_key is None
    assert cfg.notify.webhook_url is None
    assert cfg.resolve_cookies_path() is None


def test_load_config_yaml_and_env_overrides(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.yaml").write_text(
        """
whisper:
  model: medium
  compute_type: float16
mineru:
  backend: vlm-transformers
llm:
  enabled: true
  provider: openai
  model: gpt-4o
  max_chars_per_call: 10000
""",
        encoding="utf-8",
    )

    env = {
        "WHISPER_MODEL": "large-v3",
        "WHISPER_COMPUTE_TYPE": "int8",
        "MINERU_BACKEND": "pipeline",
        "GEMINI_API_KEY": "gem-secret",
        "OPENAI_API_KEY": "oa-secret",
        "OPENAI_BASE_URL": "https://api.example.com/v1",
        "LLM_PROVIDER": "gemini",
        "LLM_MODEL": "gemini-2.5-pro",
        "NOTIFY_WEBHOOK": "https://api.day.app/testkey",
    }
    cfg = load_config(drive_root=tmp_path, env=env)

    assert cfg.whisper.model == "large-v3"
    assert cfg.whisper.compute_type == "int8"
    assert cfg.mineru.backend == "pipeline"
    assert cfg.llm.provider == "gemini"
    assert cfg.llm.model == "gemini-2.5-pro"
    assert cfg.llm.gemini_api_key == "gem-secret"
    assert cfg.llm.openai_api_key == "oa-secret"
    assert cfg.llm.openai_base_url == "https://api.example.com/v1"
    assert cfg.llm.max_chars_per_call == 10000
    assert cfg.notify.webhook_url == "https://api.day.app/testkey"


def test_resolve_cookies_path(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    cookies = cfg_dir / "cookies.txt"

    cfg = load_config(drive_root=tmp_path, env={})
    assert cfg.resolve_cookies_path() is None

    # Empty cookies file should be ignored
    cookies.write_text("", encoding="utf-8")
    assert cfg.resolve_cookies_path() is None

    # Non-empty cookies file should be returned
    cookies.write_text("# Netscape HTTP Cookie File\n.bilibili.com\tTRUE\t/\n", encoding="utf-8")
    assert cfg.resolve_cookies_path() == cookies


def test_resolve_prompt_template_override_and_builtin(tmp_path: Path) -> None:
    builtin_video = resolve_prompt_template("video", drive_root=tmp_path)
    assert "timestamps" in builtin_video.lower() or "时间线" in builtin_video

    prompts_dir = tmp_path / "config" / "prompts"
    prompts_dir.mkdir(parents=True)
    (prompts_dir / "video.md").write_text("CUSTOM VIDEO PROMPT", encoding="utf-8")

    assert resolve_prompt_template("video", drive_root=tmp_path) == "CUSTOM VIDEO PROMPT"
    # Unknown kind falls back to built-in default.md
    fallback = resolve_prompt_template("unknown_kind", drive_root=tmp_path)
    assert len(fallback) > 20
