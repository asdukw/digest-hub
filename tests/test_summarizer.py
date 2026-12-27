"""Tests for optional LLM summarizer (no-key skip, Gemini, OpenAI, and chunking)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from digest_hub.config import load_config
from digest_hub.summarizer import Summarizer, split_into_chunks


def test_summarizer_skips_cleanly_with_zero_api_keys(tmp_path: Path) -> None:
    cfg = load_config(drive_root=tmp_path, env={})
    summarizer = Summarizer(cfg)
    assert summarizer.resolve_provider() is None
    assert summarizer.summarize("# Raw content\nHello world", prompt_kind="video") is None


def test_summarizer_skips_when_disabled_even_with_key(tmp_path: Path) -> None:
    cfg = load_config(
        drive_root=tmp_path,
        env={"GEMINI_API_KEY": "secret-key", "LLM_ENABLED": "false"},
    )
    summarizer = Summarizer(cfg)
    assert summarizer.resolve_provider() is None
    assert summarizer.summarize("# Raw content", prompt_kind="default") is None


def test_summarizer_gemini_rest_api(tmp_path: Path) -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "# Gemini Note\n\n- Key point 1"}]
                        }
                    }
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = load_config(
        drive_root=tmp_path,
        env={"GEMINI_API_KEY": "gem-test-key", "LLM_MODEL": "gemini-2.5-flash"},
    )
    summarizer = Summarizer(cfg, client=client)
    note = summarizer.summarize("# Raw Transcript\n[00:00] Hello", prompt_kind="video")

    assert note == "# Gemini Note\n\n- Key point 1\n"
    assert len(captured) == 1
    req = captured[0]
    assert "models/gemini-2.5-flash:generateContent" in str(req.url)
    assert req.headers["x-goog-api-key"] == "gem-test-key"
    body = json.loads(req.content.decode("utf-8"))
    assert "system_instruction" in body
    assert body["contents"][0]["parts"][0]["text"] == "# Raw Transcript\n[00:00] Hello"
    client.close()


def test_summarizer_openai_compatible_api(tmp_path: Path) -> None:
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": "# Paper Note\n\n$$E = mc^2$$"}}
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = load_config(
        drive_root=tmp_path,
        env={
            "OPENAI_API_KEY": "sk-test",
            "OPENAI_BASE_URL": "https://custom.llm.local/v1",
            "LLM_MODEL": "deepseek-chat",
        },
    )
    summarizer = Summarizer(cfg, client=client)
    note = summarizer.summarize("# Raw Paper\nEquation", prompt_kind="paper")

    assert note == "# Paper Note\n\n$$E = mc^2$$\n"
    assert len(captured) == 1
    req = captured[0]
    assert str(req.url) == "https://custom.llm.local/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content.decode("utf-8"))
    assert body["model"] == "deepseek-chat"
    assert len(body["messages"]) == 2
    client.close()


def test_summarizer_long_text_chunked_map_reduce(tmp_path: Path) -> None:
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        user_text = body["messages"][1]["content"]
        if user_text.startswith("Below are sequential section notes"):
            reply = "# Final Synthesized Note\n\nCombined all sections."
        else:
            reply = f"- Summary for call {call_count}"
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = load_config(
        drive_root=tmp_path,
        env={"OPENAI_API_KEY": "sk-chunk", "LLM_MAX_CHARS": "600"},
    )
    summarizer = Summarizer(cfg, client=client)

    long_doc = "\n\n".join(f"Paragraph {i}: " + ("word " * 40) for i in range(8))
    chunks = split_into_chunks(long_doc, 600)
    assert len(chunks) >= 3

    note = summarizer.summarize(long_doc, prompt_kind="default", title="Long Doc")
    assert note == "# Final Synthesized Note\n\nCombined all sections.\n"
    # N map calls + 1 reduce call
    assert call_count == len(chunks) + 1
    client.close()
