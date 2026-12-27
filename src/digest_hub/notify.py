"""Optional webhook notifications for digest-hub."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from digest_hub.config import NotifyConfig

logger = logging.getLogger(__name__)


def _detect_style(url: str, configured: str) -> str:
    style = (configured or "auto").strip().lower()
    if style in {"bark", "json"}:
        return style
    lower_url = url.lower()
    if "api.day.app" in lower_url or "/bark" in lower_url:
        return "bark"
    return "json"


def send_notification(
    config: NotifyConfig,
    title: str,
    message: str,
    details: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> bool:
    """Send an optional webhook notification. Never raises on failure."""
    if not config.webhook_url:
        return False

    url = config.webhook_url.strip()
    if not url:
        return False

    style = _detect_style(url, config.style)
    if style == "bark":
        payload: dict[str, Any] = {
            "title": title,
            "body": message,
        }
    else:
        combined = f"{title}\n{message}" if message else title
        payload = {
            "title": title,
            "message": message,
            "text": combined,
            "content": combined,
            "details": details or {},
        }

    close_client = client is None
    http_client = client or httpx.Client(timeout=config.timeout_seconds)
    try:
        response = http_client.post(url, json=payload)
        response.raise_for_status()
        logger.info("Sent notification (%s) to webhook.", style)
        return True
    except Exception as exc:
        logger.warning("Notification failed (ignored): %s", exc)
        return False
    finally:
        if close_client:
            http_client.close()
