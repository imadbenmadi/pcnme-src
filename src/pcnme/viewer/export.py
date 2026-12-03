"""Export the viewer with its runs to a folder that runs anywhere with Python (no repo, no packages).

    uv run python -m pcnme.viewer.export                    # seed 3000 -> ../pcnme-history-viewer
    uv run python -m pcnme.viewer.export --seeds 3000 3001 --out D:/viewer
    uv run python -m pcnme.viewer.export --seeds all        # every seed (about 20 times larger)

The folder holds the page (static/), every chosen replay pre-built and gzipped (data/), and serve.py
(standalone.py: standard library only). On the other machine: python serve.py.

The same folder is a static site: its root index.html reads data/ directly (static/js/core/api.js), so a host
with no server shows the replays (GitHub Pages: https://imadbenmadi.github.io/pcnme-history-viewer/).
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from dataclasses import asdict
from pathlib import Path

from pcnme.paths import REPO
from pcnme.viewer.sources import default_registry
from pcnme.viewer.sources.base import Registry, ReplaySource

HERE = Path(__file__).parent
DEFAULT_OUT = REPO.parent / "pcnme-history-viewer"
ONLINE = "https://imadbenmadi.github.io/pcnme-history-viewer/"
IMAGE = "https://raw.githubusercontent.com/imadbenmadi/pcnme-src/main/docs/img/viewer-compare-s3.png"

ZENODO = "https://zenodo.org/badge/DOI/10.5281/zenodo"
BADGES = (
    f"[![Dataset DOI]({ZENODO}.24500522.svg)](https://doi.org/10.5281/zenodo.24500522)\n"
    f"[![Code DOI]({ZENODO}.24526626.svg)](https://doi.org/10.5281/zenodo.24526626)"
)
README = """# PCNME results viewer

Replays of the PCNME experiments, as they happened: cars moving through the fog zones, every task
travelling to where it was placed and coming back on time, late or not at all, the queues filling, the
agent's decisions. Every scenario and method on the VFC grid and on real Luxembourg traffic (LuST), seeds
{seeds}, and the Docker testbed runs. Everything on screen comes from the runs' logs; nothing is simulated
in the page. Exported {date}.

{badges}

**Open it in the browser: [{online}]({online})** (nothing to install).
[This link]({online}#vfc/S3/pcnme/3000/fast/greedy) plays PCNME next to Greedy under overload (scenario S3).

![PCNME and Greedy side by side]({image})

Click a zone, a car or a task to see its details. **Keys:** Space play/pause · arrow keys step ·
`[` `]` speed · H hide the bar · F full screen · Esc close the panel. The address keeps the selection, so a
view can be shared as a link.

## Run it on your machine

Requires Python 3.9 or newer; nothing else is installed.

| | Windows | Linux / macOS |
| --- | --- | --- |
| Start | double-click `start.bat` | `./start.sh` |
| Stop | double-click `stop.bat` | `./stop.sh` |

It opens at http://127.0.0.1:8765.

## Source

PCNME is the MSc thesis of Imed-eddin Benmadi (ELTE, supervised by Ali Abosinnee). The code, the paper and how
it all works: [pcnme-src](https://github.com/imadbenmadi/pcnme-src). This folder was generated from it with
`uv run python -m pcnme.viewer.export`. Code: MIT. Data: CC BY 4.0.
"""


LAUNCHERS = {  # double-click on Windows; ./start.sh elsewhere
    "start.bat": '@echo off\r\ncd /d "%~dp0"\r\npython serve.py\r\npause\r\n',
    "stop.bat": '@echo off\r\ncd /d "%~dp0"\r\npython serve.py --stop\r\npause\r\n',
    "start.sh": '#!/bin/sh\ncd "$(dirname "$0")" && exec python3 serve.py "$@"\n',
    "stop.sh": '#!/bin/sh\ncd "$(dirname "$0")" && exec python3 serve.py --stop\n',
}


def static_page() -> str:
    """static/index.html for the folder's root: paths under static/, and the meta that makes api.js read data/
    (its static mode)."""
    page = (HERE / "static" / "index.html").read_text(encoding="utf-8")
    edits = (
        ('href="css/', 'href="static/css/'),
        ('src="js/', 'src="static/js/'),
        ("<title>", '<meta name="pcnme-data" content="data/">\n  <title>'),
    )
    for old, new in edits:
        if old not in page:
            raise ValueError(f"static/index.html changed: {old!r} not found")
        page = page.replace(old, new)
    return page


def export(out: Path, seeds: set[int] | None, registry: Registry | None = None, log: bool = True) -> int:
    """Write the folder; returns the number of runs. seeds=None: every seed (testbed runs always go)."""
    out.mkdir(parents=True, exist_ok=True)
    if (out / "static").exists():
        shutil.rmtree(out / "static")
    shutil.copytree(HERE / "static", out / "static")
    shutil.copy2(HERE / "standalone.py", out / "serve.py")
    (out / "index.html").write_text(static_page(), encoding="utf-8")
    (out / ".nojekyll").write_bytes(b"")  # GitHub Pages: serve the files as they are
    for name, text in LAUNCHERS.items():
        (out / name).write_bytes(text.encode())
    registry = registry or default_registry()
    sources = [s for s in registry.describe() if s["kind"] == "replay"]  # live kinds need the repo
    data = out / "data"
    (data / "runs").mkdir(parents=True, exist_ok=True)
    n = 0
    for s in sources:
        if s["status"] != "ready":
            continue
        src = registry.replay_source(s["id"])
        assert isinstance(src, ReplaySource)
        runs = [r for r in src.runs() if seeds is None or r.seed in seeds or r.mode in ("testbed", "traces")]
        (data / "status").mkdir(parents=True, exist_ok=True)
        (data / "status" / f"{s['id']}.json").write_text(json.dumps(src.status()), encoding="utf-8")
        (data / "runs" / f"{s['id']}.json").write_text(
            json.dumps([asdict(r) for r in runs]), encoding="utf-8"
        )
        folder = data / "replay" / s["id"]
        folder.mkdir(parents=True, exist_ok=True)
        for k, r in enumerate(runs, 1):
            f = folder / f"{r.run_id}.json.gz"
            stale = f.exists() and f.stat().st_mtime < src.modified(r.run_id)
            if not f.exists() or stale:  # a run rerun under its id (testbed fixes, S6) replaces its replay
                body = json.dumps(src.replay(r.run_id), separators=(",", ":"), allow_nan=False).encode()
                f.write_bytes(gzip.compress(body, 6))
            n += 1
            if log:
                print(f"\r  {s['id']}: {k}/{len(runs)} {r.run_id:<40}", end="", flush=True)
        if log:
            print()
    (data / "sources.json").write_text(json.dumps(sources), encoding="utf-8")
    label = "all" if seeds is None else ", ".join(map(str, sorted(seeds)))
    (out / "README.md").write_text(
        README.format(date=time.strftime("%d %b %Y"), seeds=label, badges=BADGES, online=ONLINE, image=IMAGE),
        encoding="utf-8",
    )
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--seeds", nargs="+", default=["3000"], help="evaluation seeds to export, or 'all'")
    a = ap.parse_args(argv)
    seeds = None if a.seeds == ["all"] else {int(x) for x in a.seeds}
    n = export(a.out, seeds)
    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file()) / 1e6
    print(f"{n} runs exported to {a.out} ({size:.0f} MB). Copy the folder, then: python serve.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
