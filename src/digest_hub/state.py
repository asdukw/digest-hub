"""Google Drive directory state machine, task discovery, and crash recovery."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
import shutil
import time
from typing import Any
from urllib.parse import urlparse

from digest_hub.config import (
    Config,
    DEFAULT_CONFIG_YAML,
    DEFAULT_COOKIES_EXAMPLE,
    load_builtin_prompts,
    load_config,
)
from digest_hub.handlers.base import Task, TaskType

logger = logging.getLogger(__name__)

WORKSPACE_DIRS = (
    "inbox",
    "processing",
    "outbox",
    "done",
    "failed",
    "config",
    "config/prompts",
    "cache",
)

PDF_EXTENSIONS = {".pdf"}
MEDIA_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".mov",
    ".webm",
    ".mp3",
    ".m4a",
    ".wav",
    ".flac",
    ".ogg",
}
URL_LIST_EXTENSIONS = {".txt", ".url"}
IGNORED_FILENAMES = {".ds_store", "desktop.ini", "thumbs.db", ".gitkeep", ".keep"}

MANIFEST_STATE_DIR = "_manifests"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def today_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def normalize_url(url: str) -> str:
    """Normalize a URL for deterministic hashing and deduplication."""
    return url.strip()


def compute_fingerprint(kind: TaskType, key: str) -> str:
    """Compute a deterministic short SHA-256 fingerprint for a task."""
    digest = hashlib.sha256(f"{kind.value}:{key}".encode("utf-8")).hexdigest()
    return digest[:12]


def make_slug(text: str, max_length: int = 56) -> str:
    """Convert a filename, title, or URL into a clean, filesystem-safe slug."""
    raw = text.strip()
    if raw.startswith(("http://", "https://")):
        parsed = urlparse(raw)
        host = (parsed.netloc or "").replace("www.", "")
        path_part = parsed.path.strip("/").replace("/", "-")
        query_part = ""
        if parsed.query:
            # Keep short useful identifier like v=... for YouTube
            match = re.search(r"(?:^|&)v=([A-Za-z0-9_-]+)", parsed.query)
            if match:
                query_part = match.group(1)
        pieces = [p for p in (host, path_part, query_part) if p]
        raw = "-".join(pieces) or "url"

    # Keep Unicode word characters (e.g. Chinese titles) and ASCII alphanumerics
    cleaned = re.sub(r"[^\w\-]+", "-", raw, flags=re.UNICODE)
    cleaned = re.sub(r"[_\-]+", "-", cleaned).strip("-").lower()
    if not cleaned:
        cleaned = "item"
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length].rstrip("-")
    return cleaned or "item"


def parse_url_list_file(path: Path) -> list[str]:
    """Parse URLs from a .txt or .url file, skipping blanks and '#' comments."""
    urls: list[str] = []
    seen: set[str] = set()
    content = path.read_text(encoding="utf-8-sig", errors="replace")
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith(";"):
            continue
        # Support Windows .url [InternetShortcut] INI format
        if line.startswith("[") and line.endswith("]"):
            continue
        if line.upper().startswith("URL="):
            line = line[4:].strip()
        if not line.startswith(("http://", "https://")):
            logger.debug("Skipping non-URL line in %s: %s", path.name, line)
            continue
        norm = normalize_url(line)
        if norm not in seen:
            seen.add(norm)
            urls.append(norm)
    return urls


def init_workspace(root: Path | str) -> Path:
    """Create the Google Drive workspace layout, default config.yaml, and prompt templates."""
    root_path = Path(root)
    for rel in WORKSPACE_DIRS:
        (root_path / rel).mkdir(parents=True, exist_ok=True)

    config_file = root_path / "config" / "config.yaml"
    if not config_file.exists():
        config_file.write_text(DEFAULT_CONFIG_YAML, encoding="utf-8")

    cookies_example = root_path / "config" / "cookies.txt.example"
    if not cookies_example.exists():
        cookies_example.write_text(DEFAULT_COOKIES_EXAMPLE, encoding="utf-8")

    prompts_dir = root_path / "config" / "prompts"
    for filename, content in load_builtin_prompts().items():
        target = prompts_dir / filename
        if not target.exists():
            target.write_text(content, encoding="utf-8")

    return root_path


def _manifest_state_path(root: Path, manifest_path: Path) -> Path:
    key = hashlib.sha256(manifest_path.name.encode("utf-8")).hexdigest()[:12]
    return root / "processing" / MANIFEST_STATE_DIR / f"{make_slug(manifest_path.stem, 32)}-{key}.json"


def load_manifest_progress(root: Path, manifest_path: Path) -> dict[str, list[str]]:
    """Load completed/failed URL tracking for a URL list manifest."""
    state_file = _manifest_state_path(root, manifest_path)
    if not state_file.is_file():
        return {"completed": [], "failed": []}
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
        return {
            "completed": list(data.get("completed", [])),
            "failed": list(data.get("failed", [])),
        }
    except Exception:
        return {"completed": [], "failed": []}


def record_manifest_url_outcome(
    root: Path,
    manifest_path: Path,
    url: str,
    succeeded: bool,
) -> dict[str, list[str]]:
    """Record a single URL outcome for its source manifest and archive if all done."""
    progress = load_manifest_progress(root, manifest_path)
    bucket = "completed" if succeeded else "failed"
    if url not in progress[bucket]:
        progress[bucket].append(url)

    state_file = _manifest_state_path(root, manifest_path)
    state_file.parent.mkdir(parents=True, exist_ok=True)
    state_file.write_text(
        json.dumps(
            {
                "manifest": manifest_path.name,
                "updated_at": utc_now_iso(),
                **progress,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return progress


def finalize_manifest_if_complete(root: Path, manifest_path: Path) -> bool:
    """Move a URL list manifest to done/ once every URL inside it is settled."""
    if not manifest_path.is_file():
        return False
    all_urls = parse_url_list_file(manifest_path)
    progress = load_manifest_progress(root, manifest_path)
    settled = set(progress["completed"]) | set(progress["failed"])
    if all_urls and not set(all_urls).issubset(settled):
        return False

    done_dir = root / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    dest = _unique_path(done_dir / manifest_path.name)
    shutil.move(str(manifest_path), str(dest))

    # Write a lightweight sidecar report if there were any URLs recorded
    if progress["completed"] or progress["failed"]:
        report_path = dest.with_suffix(dest.suffix + ".report.json")
        report_path.write_text(
            json.dumps(
                {
                    "manifest": manifest_path.name,
                    "archived_at": utc_now_iso(),
                    "completed": progress["completed"],
                    "failed": progress["failed"],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    state_file = _manifest_state_path(root, manifest_path)
    if state_file.exists():
        state_file.unlink()
    return True


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    counter = 2
    while True:
        candidate = path.with_name(f"{stem}-{counter}{suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def _is_ignored(path: Path) -> bool:
    name = path.name.lower()
    return name.startswith(".") or name in IGNORED_FILENAMES


def _classify_file(path: Path) -> TaskType | None:
    ext = path.suffix.lower()
    if ext in PDF_EXTENSIONS:
        return TaskType.PDF
    if ext in MEDIA_EXTENSIONS:
        return TaskType.MEDIA
    if ext in URL_LIST_EXTENSIONS:
        return TaskType.URL
    return None


def discover_tasks(root: Path | str) -> list[Task]:
    """Discover pending tasks from inbox/ without mutating files."""
    root_path = Path(root)
    inbox_dir = root_path / "inbox"
    if not inbox_dir.is_dir():
        return []

    tasks: list[Task] = []
    seen_fingerprints: set[str] = set()
    now_iso = utc_now_iso()

    for entry in sorted(inbox_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file() or _is_ignored(entry):
            continue

        ext = entry.suffix.lower()
        if ext in PDF_EXTENSIONS:
            fp = compute_fingerprint(TaskType.PDF, f"{entry.name}:{entry.stat().st_size}")
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
            slug = make_slug(entry.stem)
            tasks.append(
                Task(
                    task_id=f"pdf-{slug}-{fp[:8]}",
                    task_type=TaskType.PDF,
                    slug=slug,
                    title=entry.stem,
                    fingerprint=fp,
                    source_path=entry,
                    created_at=now_iso,
                )
            )
        elif ext in MEDIA_EXTENSIONS:
            fp = compute_fingerprint(TaskType.MEDIA, f"{entry.name}:{entry.stat().st_size}")
            if fp in seen_fingerprints:
                continue
            seen_fingerprints.add(fp)
            slug = make_slug(entry.stem)
            tasks.append(
                Task(
                    task_id=f"media-{slug}-{fp[:8]}",
                    task_type=TaskType.MEDIA,
                    slug=slug,
                    title=entry.stem,
                    fingerprint=fp,
                    source_path=entry,
                    created_at=now_iso,
                )
            )
        elif ext in URL_LIST_EXTENSIONS:
            progress = load_manifest_progress(root_path, entry)
            settled = set(progress["completed"]) | set(progress["failed"])
            for url in parse_url_list_file(entry):
                if url in settled:
                    continue
                fp = compute_fingerprint(TaskType.URL, url)
                if fp in seen_fingerprints:
                    continue
                seen_fingerprints.add(fp)
                slug = make_slug(url)
                tasks.append(
                    Task(
                        task_id=f"url-{slug}-{fp[:8]}",
                        task_type=TaskType.URL,
                        slug=slug,
                        title=url,
                        fingerprint=fp,
                        source_url=url,
                        manifest_path=entry,
                        manifest_name=entry.name,
                        created_at=now_iso,
                    )
                )
        else:
            logger.debug("Ignoring unsupported inbox file: %s", entry.name)

    return tasks


def _entry_age_seconds(path: Path) -> float:
    meta_file = path / "task.json" if path.is_dir() else path
    if meta_file.is_file():
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            ts = data.get("claimed_at") or data.get("updated_at")
            if ts:
                dt = datetime.fromisoformat(ts)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds())
        except Exception:
            pass
    try:
        return max(0.0, time.time() - path.stat().st_mtime)
    except OSError:
        return 0.0


def _inspect_processing_entries(root: Path, stale_after_seconds: float) -> list[dict[str, Any]]:
    """Return metadata on entries currently inside processing/."""
    proc_dir = root / "processing"
    if not proc_dir.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for entry in sorted(proc_dir.iterdir(), key=lambda p: p.name.lower()):
        if entry.name == MANIFEST_STATE_DIR or _is_ignored(entry):
            continue
        age = _entry_age_seconds(entry)
        is_stale = age >= stale_after_seconds
        task_type: str | None = None
        if entry.is_dir():
            meta_file = entry / "task.json"
            if meta_file.is_file():
                try:
                    data = json.loads(meta_file.read_text(encoding="utf-8"))
                    task_type = data.get("task_type")
                except Exception:
                    pass
            if task_type is None:
                for child in entry.iterdir():
                    if child.is_file() and child.name != "task.json":
                        classified = _classify_file(child)
                        if classified:
                            task_type = classified.value
                            break
        elif entry.is_file():
            classified = _classify_file(entry)
            if classified:
                task_type = classified.value

        entries.append(
            {
                "path": entry,
                "age_seconds": age,
                "is_stale": is_stale,
                "task_type": task_type,
            }
        )
    return entries


def recover_stale_tasks(
    root: Path | str,
    stale_after_seconds: float = 1800.0,
) -> list[str]:
    """Recover stale tasks left in processing/ after an unexpected disconnect."""
    root_path = Path(root)
    inbox_dir = root_path / "inbox"
    inbox_dir.mkdir(parents=True, exist_ok=True)
    recovered: list[str] = []

    for info in _inspect_processing_entries(root_path, stale_after_seconds):
        if not info["is_stale"]:
            continue
        entry: Path = info["path"]
        if entry.is_file():
            dest = _unique_path(inbox_dir / entry.name)
            shutil.move(str(entry), str(dest))
            recovered.append(entry.name)
            logger.warning("Recovered stale loose file from processing/: %s -> inbox/", entry.name)
            continue

        if entry.is_dir():
            meta_file = entry / "task.json"
            meta: dict[str, Any] = {}
            if meta_file.is_file():
                try:
                    meta = json.loads(meta_file.read_text(encoding="utf-8"))
                except Exception:
                    meta = {}

            moved_any = False
            for child in list(entry.iterdir()):
                if child.name == "task.json":
                    continue
                if child.is_file():
                    dest = _unique_path(inbox_dir / child.name)
                    shutil.move(str(child), str(dest))
                    moved_any = True

            # URL tasks stay listed in their inbox manifest (or if orphan, write back a .txt)
            if not moved_any and meta.get("task_type") == TaskType.URL.value:
                manifest_name = meta.get("manifest_name")
                url = meta.get("source_url")
                if url and (not manifest_name or not (inbox_dir / manifest_name).is_file()):
                    orphan_file = _unique_path(inbox_dir / f"recovered-{entry.name}.txt")
                    orphan_file.write_text(f"{url}\n", encoding="utf-8")

            shutil.rmtree(entry, ignore_errors=True)
            recovered.append(entry.name)
            logger.warning("Recovered stale processing task: %s", entry.name)

    return recovered


def claim_task(root: Path | str, task: Task) -> tuple[Task, Path]:
    """Stage a task into processing/<task_id>/ with a task.json lock record."""
    root_path = Path(root)
    proc_task_dir = root_path / "processing" / task.task_id
    proc_task_dir.mkdir(parents=True, exist_ok=True)

    claimed_source: Path | None = task.source_path
    if task.task_type in (TaskType.PDF, TaskType.MEDIA) and task.source_path is not None:
        dest = proc_task_dir / task.source_path.name
        shutil.move(str(task.source_path), str(dest))
        claimed_source = dest

    claimed = Task(
        task_id=task.task_id,
        task_type=task.task_type,
        slug=task.slug,
        title=task.title,
        fingerprint=task.fingerprint,
        source_path=claimed_source,
        source_url=task.source_url,
        manifest_path=task.manifest_path,
        manifest_name=task.manifest_name,
        created_at=task.created_at or utc_now_iso(),
    )

    meta = claimed.to_dict()
    meta["claimed_at"] = utc_now_iso()
    (proc_task_dir / "task.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return claimed, proc_task_dir


def resolve_outbox_dir(
    root: Path | str,
    task: Task,
    date_prefix: str | None = None,
) -> Path:
    """Resolve an idempotent, collision-safe outbox/<date>_<slug> directory."""
    root_path = Path(root)
    outbox_root = root_path / "outbox"
    outbox_root.mkdir(parents=True, exist_ok=True)

    prefix = date_prefix or today_str()
    base_name = f"{prefix}_{task.slug}"
    candidate = outbox_root / base_name

    if not candidate.exists():
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    # If the existing directory belongs to the same task fingerprint, reuse idempotently.
    meta_file = candidate / "meta.json"
    if meta_file.is_file():
        try:
            existing_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if existing_meta.get("fingerprint") == task.fingerprint:
                return candidate
        except Exception:
            pass

    # Different task collided on the same date+slug -> disambiguate with fingerprint
    disambiguated = outbox_root / f"{base_name}-{task.fingerprint[:6]}"
    disambiguated.mkdir(parents=True, exist_ok=True)
    return disambiguated


def complete_task(
    root: Path | str,
    task: Task,
    proc_task_dir: Path,
    keep_source_in_done: bool = True,
) -> None:
    """Archive completed source file to done/ (or mark manifest URL done) and clean processing/."""
    root_path = Path(root)
    done_dir = root_path / "done"
    done_dir.mkdir(parents=True, exist_ok=True)

    if task.task_type in (TaskType.PDF, TaskType.MEDIA) and task.source_path is not None:
        if task.source_path.is_file():
            if keep_source_in_done:
                dest = _unique_path(done_dir / task.source_path.name)
                shutil.move(str(task.source_path), str(dest))
            else:
                task.source_path.unlink()
    elif task.task_type == TaskType.URL and task.manifest_path is not None and task.source_url:
        record_manifest_url_outcome(root_path, task.manifest_path, task.source_url, succeeded=True)
        finalize_manifest_if_complete(root_path, task.manifest_path)

    shutil.rmtree(proc_task_dir, ignore_errors=True)


def fail_task(
    root: Path | str,
    task: Task,
    proc_task_dir: Path,
    error_text: str,
    date_prefix: str | None = None,
) -> Path:
    """Move a failed task into failed/<date>_<slug>/ with error.log and clean processing/."""
    root_path = Path(root)
    failed_root = root_path / "failed"
    failed_root.mkdir(parents=True, exist_ok=True)

    prefix = date_prefix or today_str()
    failed_dir = _unique_path(failed_root / f"{prefix}_{task.slug}")
    failed_dir.mkdir(parents=True, exist_ok=True)

    if task.task_type in (TaskType.PDF, TaskType.MEDIA) and task.source_path is not None:
        if task.source_path.is_file():
            shutil.move(str(task.source_path), str(failed_dir / task.source_path.name))
    elif task.task_type == TaskType.URL and task.source_url:
        (failed_dir / "url.txt").write_text(f"{task.source_url}\n", encoding="utf-8")
        if task.manifest_path is not None:
            record_manifest_url_outcome(
                root_path, task.manifest_path, task.source_url, succeeded=False
            )
            finalize_manifest_if_complete(root_path, task.manifest_path)

    log_body = (
        f"timestamp: {utc_now_iso()}\n"
        f"task_id: {task.task_id}\n"
        f"task_type: {task.task_type.value}\n"
        f"source: {task.source_url or task.source_path}\n"
        f"\n{error_text.strip()}\n"
    )
    (failed_dir / "error.log").write_text(log_body, encoding="utf-8")

    shutil.rmtree(proc_task_dir, ignore_errors=True)
    return failed_dir


def inspect_inbox(
    root: Path | str,
    stale_after_seconds: float = 1800.0,
    config: Config | None = None,
) -> dict[str, Any]:
    """Inspect inbox/ and stale processing/ tasks to report counts and needed capabilities."""
    root_path = Path(root)
    cfg = config if config is not None else load_config(drive_root=root_path)
    tasks = discover_tasks(root_path)

    counts = {"url": 0, "media": 0, "pdf": 0}
    for task in tasks:
        counts[task.task_type.value] += 1

    proc_entries = _inspect_processing_entries(root_path, stale_after_seconds)
    inbox_urls = {t.source_url for t in tasks if t.task_type == TaskType.URL and t.source_url}
    stale_count = 0
    for info in proc_entries:
        if info["is_stale"]:
            stale_count += 1
            t = info.get("task_type")
            if t == TaskType.URL.value:
                # Avoid double-counting a stale URL task already present in its inbox manifest
                meta_file = info["path"] / "task.json" if info["path"].is_dir() else None
                stale_url = None
                if meta_file and meta_file.is_file():
                    try:
                        stale_url = json.loads(meta_file.read_text(encoding="utf-8")).get("source_url")
                    except Exception:
                        stale_url = None
                if stale_url and stale_url in inbox_urls:
                    continue
            if t in counts:
                counts[t] += 1

    total = counts["url"] + counts["media"] + counts["pdf"]
    configured_cookies = cfg.configured_cookies_path()
    cookies_path = str(configured_cookies) if configured_cookies is not None else None
    cookies_valid = cfg.has_valid_cookies()
    require_cookies = bool(cfg.ytdlp.require_cookies)

    warnings: list[str] = []
    if counts["url"] > 0 and not cookies_valid:
        if require_cookies:
            warnings.append(cfg.missing_cookies_message())
        else:
            warnings.append(
                f"cookies.txt is missing or empty at {cookies_path or 'config/cookies.txt'}; "
                "Bilibili / YouTube URL downloads may fail without Netscape-format cookies."
            )

    return {
        "root": str(root_path),
        "total_tasks": total,
        "counts": counts,
        "stale_processing": stale_count,
        "needs_whisper": (counts["url"] + counts["media"]) > 0,
        "needs_ytdlp": counts["url"] > 0,
        "needs_mineru": counts["pdf"] > 0,
        "cookies_path": cookies_path,
        "cookies_valid": cookies_valid,
        "require_cookies": require_cookies,
        "warnings": warnings,
        "tasks": [
            {
                "task_id": t.task_id,
                "task_type": t.task_type.value,
                "title": t.title,
                "slug": t.slug,
                "source": t.source_url or (str(t.source_path) if t.source_path else None),
            }
            for t in tasks
        ],
    }
