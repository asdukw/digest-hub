"""Tests for optional webhook notifications."""

from __future__ import annotations

import json

import httpx

from digest_hub.config import NotifyConfig
from digest_hub.notify import send_notification


def test_notify_silent_noop_when_unset() -> None:
    assert send_notification(NotifyConfig(webhook_url=None), "title", "msg") is False


def test_notify_json_and_bark_styles() -> None:
    payloads: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(200, json={"ok": True})

    client = httpx.Client(transport=httpx.MockTransport(handler))

    ok_json = send_notification(
        NotifyConfig(webhook_url="https://hooks.example.com/notify"),
        title="Batch done",
        message="2/2 succeeded",
        details={"succeeded": 2},
        client=client,
    )
    assert ok_json is True
    assert payloads[0][1]["title"] == "Batch done"
    assert payloads[0][1]["details"] == {"succeeded": 2}

    ok_bark = send_notification(
        NotifyConfig(webhook_url="https://api.day.app/device123"),
        title="Batch done",
        message="2/2 succeeded",
        client=client,
    )
    assert ok_bark is True
    assert payloads[1][1] == {"title": "Batch done", "body": "2/2 succeeded"}
    client.close()


def test_notify_never_raises_on_http_error() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    client = httpx.Client(transport=httpx.MockTransport(failing_handler))
    ok = send_notification(
        NotifyConfig(webhook_url="https://hooks.example.com/fail"),
        title="Test",
        message="Body",
        client=client,
    )
    assert ok is False
    client.close()
