"""Structural validation tests for colab/worker.ipynb."""

from __future__ import annotations

import json
from pathlib import Path


def _load_notebook() -> dict:
    nb_path = Path(__file__).resolve().parents[1] / "colab" / "worker.ipynb"
    assert nb_path.is_file(), f"Missing notebook at {nb_path}"
    return json.loads(nb_path.read_text(encoding="utf-8"))


def _cell_source(cell: dict) -> str:
    src = cell.get("source", "")
    return "".join(src) if isinstance(src, list) else str(src)


def test_notebook_structure_and_four_cells() -> None:
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    cells = nb["cells"]
    assert len(cells) == 4
    assert all(c["cell_type"] == "code" for c in cells)

    c1, c2, c3, c4 = (_cell_source(c) for c in cells)

    # Every cell must be valid Python syntax
    for idx, src in enumerate((c1, c2, c3, c4), start=1):
        compile(src, f"worker.ipynb#cell-{idx}", "exec")

    # Cell 1: Mount Drive, #@param fields, live REPO_URL, safe Colab Secrets, cache env vars
    assert "#@param" in c1
    assert "DRIVE_ROOT" in c1
    assert "REPO_URL" in c1
    assert "https://github.com/asdukw/digest-hub.git" in c1
    assert "YOUR_USERNAME" not in c1
    assert "REPO_BRANCH" in c1
    assert "AUTO_UNASSIGN = True" in c1
    assert "drive.mount" in c1
    assert "userdata" in c1
    assert "HF_HOME" in c1
    assert "TORCH_HOME" in c1
    assert "XDG_CACHE_HOME" in c1

    # Cell 2: Clone/pull, uv install, init + inspect --json, cookies guard, conditional GPU deps
    assert "git" in c2
    assert "uv" in c2
    assert "digest-worker" in c2
    assert "init" in c2
    assert "inspect" in c2 and "--json" in c2
    assert "cookies_valid" in c2
    assert c2.index("cookies_valid") < c2.index("faster-whisper")
    assert "AUTO_UNASSIGN" in c2
    assert "needs_whisper" in c2
    assert "needs_mineru" in c2
    assert "faster-whisper" in c2
    assert "yt-dlp" in c2
    assert "mineru[full]" in c2

    # Cell 3: Run inside try ... finally with runtime.unassign()
    assert "digest-worker" in c3 and "run" in c3
    assert "try:" in c3
    assert "finally:" in c3
    assert "runtime.unassign()" in c3
    assert c3.index("finally:") < c3.index("runtime.unassign()")

    # Cell 4: Optional interactive inspection helper
    assert "outbox" in c4
    assert "failed" in c4
