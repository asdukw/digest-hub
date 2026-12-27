"""Allow invoking the CLI via `python -m digest_hub`."""

from __future__ import annotations

import sys

from digest_hub.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
