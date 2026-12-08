"""Record a clip of the PCNME results viewer for the video (frame-exact, not a screen recording).

It serves an exported viewer (the pcnme-history-viewer repository, or the folder written by
`uv run python -m pcnme.viewer.export`), opens a run, and steps the viewer's clock one video frame at a
time, so every frame is drawn from the run's logs at exactly that moment.

    uv run --with playwright python video/capture_viewer.py --viewer ../pcnme-history-viewer
    uv run --with playwright python video/capture_viewer.py --viewer ../pcnme-history-viewer \
        --run "vfc/S3/pcnme/3000/fast/greedy" --start 44 --seconds 13 --out video/assets/viewer-s3.mp4

--speed sets how many seconds of the run pass per second of video (1 = real time).
"""

from __future__ import annotations

import argparse
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from render import find_ffmpeg  # noqa: E402 - same ffmpeg lookup as the renderer


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--viewer", required=True, help="folder of an exported viewer (contains serve.py)")
    ap.add_argument("--run", default="vfc/S3/pcnme/3000/fast/greedy", help="the viewer's address after '#'")
    ap.add_argument("--start", type=float, default=44.0, help="run time of the first frame, seconds")
    ap.add_argument("--seconds", type=float, default=13.0, help="length of the clip, seconds of video")
    ap.add_argument("--speed", type=float, default=1.0, help="seconds of the run per second of video")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--width", type=int, default=1600)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--theme", choices=["dark", "light"], default="dark")
    ap.add_argument("--out", default=str(HERE / "assets" / "viewer-s3.mp4"))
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
        for _ in range(50):  # wait for the server
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        with sync_playwright() as p:
            try:
                browser = p.chromium.launch(channel="chrome") if args.chrome else p.chromium.launch()
            except PlaywrightError:
                browser = p.chromium.launch(channel="chrome")
            page = browser.new_page(viewport={"width": args.width, "height": args.height}, color_scheme=args.theme)
            page.goto(f"http://127.0.0.1:{port}/#{args.run}")  # serve.py serves the viewer at the root
            # the run is loaded when the time slider has a range and the progress bar is gone
            page.wait_for_function("+document.getElementById('time').max > 1 && !document.getElementById('progress').classList.contains('on')", timeout=60000)
            page.mouse.move(args.width - 2, args.height - 2)
            page.evaluate("document.getElementById('time').step = 'any'")
            page.wait_for_timeout(500)
            enc = subprocess.Popen(
                [ffmpeg, "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(args.fps), "-c:v", "mjpeg", "-i", "-",
                 "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", str(tmp)],
                stdin=subprocess.PIPE)
            assert enc.stdin is not None
            for i in range(n):
                t = args.start + i * args.speed / args.fps
                page.evaluate(
                    """t => { const s = document.getElementById('time'); s.value = t;
                              s.dispatchEvent(new Event('input', { bubbles: true })); }""", t)
                page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                enc.stdin.write(page.screenshot(type="jpeg", quality=92))
                print(f"\r  frame {i + 1}/{n}", end="", flush=True)
            print()
            enc.stdin.close()
            if enc.wait() != 0:
                sys.exit("ffmpeg failed")
            browser.close()
        tmp.replace(out)
        print(f"  {out}")
    finally:
        server.terminate()


if __name__ == "__main__":
    main()
