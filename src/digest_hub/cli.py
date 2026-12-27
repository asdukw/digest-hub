"""Command-line interface (`digest-worker`) for digest-hub."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Sequence

from digest_hub import __version__
from digest_hub.config import load_config
from digest_hub.runner import run_batch
from digest_hub.state import init_workspace, inspect_inbox


def _configure_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="digest-worker",
        description="Elastic Google Colab GPU content-digestion pipeline backed by Google Drive.",
    )
    parser.add_argument("--version", action="version", version=f"digest-hub {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging.")

    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init", help="Initialize the Google Drive workspace layout.")
    p_init.add_argument("--root", required=True, help="Path to the digest-hub Drive root folder.")

    p_inspect = sub.add_parser(
        "inspect",
        help="Inspect inbox tasks and required dependency capabilities.",
    )
    p_inspect.add_argument("--root", required=True, help="Path to the digest-hub Drive root folder.")
    p_inspect.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Output machine-readable JSON.",
    )

    p_run = sub.add_parser("run", help="Process all pending tasks in inbox/.")
    p_run.add_argument("--root", required=True, help="Path to the digest-hub Drive root folder.")
    p_run.add_argument(
        "--workdir",
        default=None,
        help="Local scratch working directory (fast local disk, not Google Drive).",
    )
    p_run.add_argument(
        "--dry-run",
        action="store_true",
        help="Discover and print pending tasks without processing or mutating files.",
    )
    p_run.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM note.md refinement even if API keys are configured.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(verbose=args.verbose)

    root = Path(args.root)

    if args.command == "init":
        created = init_workspace(root)
        print(f"Initialized digest-hub workspace at: {created}")
        return 0

    if args.command == "inspect":
        cfg = load_config(drive_root=root)
        stale_seconds = cfg.pipeline.stale_processing_minutes * 60.0
        info = inspect_inbox(root, stale_after_seconds=stale_seconds, config=cfg)
        if args.as_json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            counts = info["counts"]
            print(f"Workspace: {info['root']}")
            print(
                f"Pending tasks: {info['total_tasks']} "
                f"(url={counts['url']}, media={counts['media']}, pdf={counts['pdf']}, "
                f"stale_processing={info['stale_processing']})"
            )
            print(
                f"Capabilities needed: whisper={info['needs_whisper']}, "
                f"yt-dlp={info['needs_ytdlp']}, mineru={info['needs_mineru']}"
            )
            cookies_status = "valid" if info["cookies_valid"] else "missing/empty"
            print(
                f"Cookies: {cookies_status} ({info['cookies_path'] or 'unconfigured'}, "
                f"required_for_url={info['require_cookies']})"
            )
            for warning in info["warnings"]:
                print(f"WARNING: {warning}")
            for item in info["tasks"]:
                print(f"  - [{item['task_type']}] {item['title']}")
        return 0

    if args.command == "run":
        summary = run_batch(
            drive_root=root,
            workdir=args.workdir,
            dry_run=args.dry_run,
            no_llm=args.no_llm,
        )
        print(
            f"Finished batch: total={summary.total}, succeeded={summary.succeeded}, "
            f"failed={summary.failed}, recovered={summary.recovered}"
            + (" (dry-run)" if summary.dry_run else "")
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
