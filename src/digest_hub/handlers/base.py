"""Base types and handler interface for digest-hub."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import yaml

from digest_hub.config import Config


class TaskType(str, Enum):
    URL = "url"
    MEDIA = "media"
    PDF = "pdf"


@dataclass
class Task:
    task_id: str
    task_type: TaskType
    slug: str
    title: str
    fingerprint: str
    source_path: Path | None = None
    source_url: str | None = None
    manifest_path: Path | None = None
    manifest_name: str | None = None
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "slug": self.slug,
            "title": self.title,
            "fingerprint": self.fingerprint,
            "source_path": str(self.source_path) if self.source_path else None,
            "source_url": self.source_url,
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "manifest_name": self.manifest_name,
            "created_at": self.created_at,
        }


@dataclass
class DigestResult:
    raw_markdown: str
    title: str
    source_type: str
    prompt_kind: str = "default"
    metadata: dict[str, Any] = field(default_factory=dict)
    assets: list[Path] = field(default_factory=list)


def format_yaml_frontmatter(metadata: dict[str, Any]) -> str:
    """Serialize metadata as a YAML frontmatter header."""
    cleaned = {k: v for k, v in metadata.items() if v is not None}
    dumped = yaml.safe_dump(
        cleaned,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    ).strip()
    return f"---\n{dumped}\n---\n"


class BaseHandler(ABC):
    """Abstract base class for content-type handlers."""

    @abstractmethod
    def handle(
        self,
        task: Task,
        workdir: Path,
        outbox_dir: Path,
        config: Config,
    ) -> DigestResult:
        """Process a claimed task into raw Markdown and optional assets."""
