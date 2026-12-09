"""Record a clip of the PCNME results viewer for the video (frame-exact, not a screen recording).

It serves an exported viewer (the pcnme-history-viewer repository, or the folder written by
`uv run python -m pcnme.viewer.export`), opens a run in compare mode, and steps the viewer's clock one
video frame at a time, so every frame is drawn from the run's logs at exactly that moment.

    uv run --with playwright --with numpy --with pillow --with imageio-ffmpeg python video/capture_viewer.py --viewer ../pcnme-history-viewer

Writes two files:
    assets/viewer.mp4    the recording (viewport 1600x900 at 2x pixel density = 3200x1800)
    assets/viewer.json   where things are, in viewport pixels: each pane, the part of its map that holds the
                         city, and its live "on time" / "dropped" figures. The footage scene uses it to crop
                         the two panes for the phone format and to place its highlights, so nothing has to be
                         measured by hand after a new recording.

--speed sets how many seconds of the run pass per second of video (1 = real time).
"""

from __future__ import annotations

import argparse
import io
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render import find_ffmpeg  # noqa: E402 - same ffmpeg lookup as the renderer

READY = "+document.getElementById('time').max > 1 && !document.getElementById('progress').classList.contains('on')"
SET_TIME = """t => { const s = document.getElementById('time'); s.step = 'any'; s.value = t;
                    s.dispatchEvent(new Event('input', { bubbles: true })); }"""
GEOMETRY = """() => {
  const box = (e) => { const r = e.getBoundingClientRect(); return [r.left, r.top, r.right, r.bottom].map(Math.round); };
  return [...document.querySelectorAll('#stage .pane')].map((p) => ({
    title: p.querySelector('.pane-title')?.firstChild?.textContent?.trim() || '',
    pane: box(p),
    head: box(p.querySelector('.pane-head')),
    map: box(p.querySelector('.canvas-wrap')),
    stats: Object.fromEntries([...p.querySelectorAll('[data-k]')].map((e) => [e.dataset.k, box(e.closest('.stat'))])),
  }));
}"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def content_box(png: bytes, area: list[int], scale: float) -> list[int]:
    """The part of a pane's map area that is not plain background (the city, zones and cloud), in viewport px."""
    import numpy as np
    from PIL import Image

    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(int)
    x0, y0, x1, y1 = (round(v * scale) for v in area)
    crop = img[y0:y1, x0:x1]
    bg = np.median(crop.reshape(-1, 3), axis=0)
    diff = np.abs(crop - bg).sum(axis=2) > 30
    rows, cols = np.where(diff.any(axis=1))[0], np.where(diff.any(axis=0))[0]
    if len(rows) == 0:
        return area
    pad = 12 * scale
    bx = [x0 + cols[0] - pad, y0 + rows[0] - pad, x0 + cols[-1] + pad, y0 + rows[-1] + pad]
    return [round(max(area[0] * scale, bx[0]) / scale), round(max(area[1] * scale, bx[1]) / scale),
            round(min(area[2] * scale, bx[2]) / scale), round(min(area[3] * scale, bx[3]) / scale)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer", required=True, help="folder of an exported viewer (contains serve.py)")
    ap.add_argument("--run", default="vfc/S3/pcnme/3000/fast/greedy", help="the viewer's address after '#'")
    ap.add_argument("--start", type=float, default=44.0, help="run time of the first frame, seconds")
    ap.add_argument("--seconds", type=float, default=14.0, help="length of the clip, seconds of video")
    ap.add_argument("--speed", type=float, default=1.0, help="seconds of the run per second of video")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--scale", type=float, default=2.0, help="pixel density of the recording")
    ap.add_argument("--theme", choices=["light", "dark"], default="light")
    ap.add_argument("--out", default=str(HERE / "assets" / "viewer.mp4"))
    ap.add_argument("--chrome", action="store_true", help="use the installed Chrome instead of Playwright's Chromium")
    args = ap.parse_args()

    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    viewer = Path(args.viewer).resolve()
    if not (viewer / "serve.py").exists():
        sys.exit(f"{viewer} has no serve.py: point --viewer at an exported viewer")
    port = free_port()
    server = subprocess.Popen([sys.executable, "serve.py", "--port", str(port), "--no-browser"], cwd=viewer,
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    ffmpeg = find_ffmpeg()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".part.mp4")
    n = round(args.seconds * args.fps)
    try:
        for _ in range(100):  # wait for the server
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel="chrome") if args.chrome else p.chromium.launch()
            except PlaywrightError:
                browser = p.chromium.launch(channel="chrome")
            page = browser.new_page(viewport={"width": args.width, "height": args.height},
                                    device_scale_factor=args.scale, color_scheme=args.theme)
            page.goto(f"http://127.0.0.1:{port}/#{args.run}")  # serve.py serves the viewer at the root
            page.wait_for_function(READY, timeout=60000)
            page.mouse.move(args.width - 2, args.height - 2)
            page.evaluate(SET_TIME, args.start)
            page.wait_for_timeout(800)
            geo = page.evaluate(GEOMETRY)
            first = page.screenshot(type="png")
            for pane in geo:
                pane["city"] = content_box(first, pane["map"], args.scale)
            meta = {"viewport": [args.width, args.height], "scale": args.scale, "run": args.run,
                    "start": args.start, "speed": args.speed, "theme": args.theme, "panes": geo}
            enc = subprocess.Popen(
                [ffmpeg, "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(args.fps), "-c:v", "mjpeg", "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", str(tmp)],
                stdin=subprocess.PIPE)
            assert enc.stdin is not None
            for i in range(n):
                page.evaluate(SET_TIME, args.start + i * args.speed / args.fps)
                page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                enc.stdin.write(page.screenshot(type="jpeg", quality=92))
                print(f"\r  frame {i + 1}/{n}", end="", flush=True)
            print()
            enc.stdin.close()
            if enc.wait() != 0:
                sys.exit("ffmpeg failed")
            browser.close()
        tmp.replace(out)
        out.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"  {out}\n  {out.with_suffix('.json')}")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
