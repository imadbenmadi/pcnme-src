"""Render the PCNME explainer video from script.yaml.

Usage (from the repository root):

    uv run --with playwright --with pyyaml --with numpy python video/render.py            # whole video
    uv run --with playwright --with pyyaml --with numpy python video/render.py --scene results
    uv run --with playwright --with pyyaml --with numpy python video/render.py --still where:8.5
    uv run --with playwright --with pyyaml --with numpy python video/render.py --force   # ignore the cache

What it writes (all under video/out/):

    clips/NN-<scene>.mp4   one silent clip per scene, 1920x1080, same encoder settings (for CapCut)
    PCNME-silent.mp4       all clips joined
    music.wav              the generated soundtrack, timed to the scenes
    PCNME.mp4              the full video with the soundtrack
    narration.md           the voiceover script, scene by scene, with start times
    captions.srt           subtitles of the narration, for YouTube
    stills/                single frames from --still

Only scenes whose text, timing, theme, assets or drawing code changed are rendered again.
Needs ffmpeg (on PATH, or `--with imageio-ffmpeg`) and a Chromium for Playwright
(`uv run --with playwright playwright install chromium` once, or `--chrome` to use an installed Chrome).
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import csv
import functools
import hashlib
import http.server
import json
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
CLIPS = OUT / "clips"
TMP = OUT / "tmp"
WORDS_PER_SECOND = 2.6  # a calm narration pace
BATCH = 15  # frames per round trip to the browser


# ---- script ------------------------------------------------------------------------------------
def load_script(path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    known = set(re.findall(r"^  (\w+)\(ctx, t, env\)", (HERE / "engine" / "scenes.js").read_text(encoding="utf-8"), re.M))
    ids = [s["id"] for s in cfg["scenes"]]
    unknown = [i for i in ids if i not in known]
    if unknown:
        sys.exit(f"script.yaml: unknown scene id(s) {unknown}; known: {sorted(known)}")
    if len(set(ids)) != len(ids):
        sys.exit("script.yaml: a scene id appears twice")
    for s in cfg["scenes"]:
        s["duration"] = float(s["duration"])
        s.setdefault("text", {})
        s["text"] = s["text"] or {}
        need = words(s.get("narration", "")) / WORDS_PER_SECOND + 0.8
        if s.get("narration") and need > s["duration"]:
            print(f"  note: '{s['id']}' narration needs about {need:.1f} s but the scene lasts {s['duration']:.1f} s")
    return cfg


def words(textv: str) -> int:
    return len((textv or "").split())


# ---- data and footage --------------------------------------------------------------------------
def prepare_training_data(rel: str, refresh: bool) -> None:
    """data/training-S3.json: the on-time share per training episode, PCNME vs the same network from scratch."""
    dst = HERE / rel
    if dst.exists() and not refresh:
        return
    src = ROOT / "data" / "vfc" / "train"
    series: dict[str, list[float]] = {}
    for key, folder in (("pcnme", "S3-pcnme"), ("scratch", "S3-d3qn-scratch")):
        f = src / folder / "episodes.csv"
        if not f.exists():
            if dst.exists():
                return
            sys.exit(f"missing {f}: cannot build {rel}")
        with f.open(encoding="utf-8") as fh:
            series[key] = [round(float(r["on_time"]), 5) for r in csv.DictReader(fh)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"source": "data/vfc/train/S3-*/episodes.csv (on_time)", **series}), encoding="utf-8")


def extract_footage(ffmpeg: str, scene: dict[str, Any], fps: int, width: int) -> None:
    src = HERE / scene["footage"]
    if not src.exists():
        print(f"  note: {scene['footage']} not found; '{scene['id']}' shows an empty window (run capture_viewer.py)")
        return
    d = TMP / "footage" / scene["id"]
    stamp = d / ".source"
    key = f"{src.stat().st_size}:{src.stat().st_mtime_ns}:{fps}"
    if not (stamp.exists() and stamp.read_text() == key):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        run([ffmpeg, "-v", "error", "-i", str(src), "-vf", f"fps={fps},scale={width}:-2", "-q:v", "3", str(d / "f%05d.jpg")])
        stamp.write_text(key)
    count = len(list(d.glob("f*.jpg")))
    scene["footage_frames"] = {"dir": d.relative_to(HERE).as_posix(), "count": count, "fps": fps}


# ---- tools -------------------------------------------------------------------------------------
def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    with contextlib.suppress(ImportError):
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    sys.exit("ffmpeg not found: install it (winget install ffmpeg) or add `--with imageio-ffmpeg` to the uv command")


def run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"command failed ({res.returncode}): {' '.join(cmd[:6])} …\n{res.stderr[-2000:]}")


@contextlib.contextmanager
def serve(directory: Path):
    handler = functools.partial(QuietHandler, directory=str(directory))
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:  # noqa: D401 - silence per-request logs
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


@contextlib.contextmanager
def browser_page(base: str, cfg: dict[str, Any], use_chrome: bool):
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    v = cfg["video"]
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome") if use_chrome else p.chromium.launch()
        except PlaywrightError:
            if use_chrome:
                raise
            print("  Playwright's Chromium is missing; using the installed Chrome")
            browser = p.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": v["width"], "height": v["height"]})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/engine/index.html")
        page.wait_for_function("window.PCNME !== undefined")
        page.evaluate("cfg => window.PCNME.load(cfg)", cfg)
        if errors:
            sys.exit(f"engine error: {errors[0]}")
        try:
            yield page, errors
        finally:
            browser.close()


# ---- rendering ---------------------------------------------------------------------------------
def engine_hash() -> str:
    h = hashlib.sha256()
    for f in sorted((HERE / "engine").glob("*.js")):
        h.update(f.read_bytes())
    return h.hexdigest()


def scene_hash(cfg: dict[str, Any], scene: dict[str, Any], eng: str) -> str:
    """Everything that can change a scene's pixels."""
    parts = {
        "engine": eng, "scene": scene, "video": cfg["video"], "theme": cfg["theme"], "author": cfg["author"],
        "project": cfg["project"], "links": cfg.get("links"), "results": cfg.get("results"),
    }
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    h = hashlib.sha256(blob)
    for rel in [cfg["author"].get("photo"), scene.get("data"), scene.get("footage")]:
        if rel and (HERE / rel).exists():
            h.update((HERE / rel).read_bytes())
    return h.hexdigest()[:16]


def render_scene(page: Any, errors: list[str], ffmpeg: str, cfg: dict[str, Any], scene: dict[str, Any], dst: Path) -> None:
    v = cfg["video"]
    fps, n = int(v["fps"]), round(scene["duration"] * v["fps"])
    tmp = dst.with_name(dst.stem + ".part.mp4")  # still ends in .mp4; renamed only when ffmpeg succeeds
    cmd = [
        ffmpeg, "-y", "-v", "error", "-f", "image2pipe", "-framerate", str(fps), "-c:v", "mjpeg", "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(v["crf"]), "-pix_fmt", "yuv420p", "-r", str(fps),
        "-g", str(fps * 2), "-movflags", "+faststart", str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for start in range(0, n, BATCH):
            times = [i / fps for i in range(start, min(n, start + BATCH))]
            for b64 in page.evaluate("([id, ts]) => window.PCNME.frames(id, ts)", [scene["id"], times]):
                proc.stdin.write(base64.b64decode(b64))
            if errors:
                raise RuntimeError(f"engine error in '{scene['id']}': {errors[0]}")
            print(f"\r  {scene['id']:<10} {min(n, start + BATCH):>4}/{n} frames", end="", flush=True)
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode() if proc.stderr else ""
        code = proc.wait()
    print()
    if code != 0:
        tmp.unlink(missing_ok=True)
        sys.exit(f"ffmpeg failed on '{scene['id']}': {err[-1500:]}")
    tmp.replace(dst)


def write_still(page: Any, cfg: dict[str, Any], spec: str) -> None:
    sid, _, ts = spec.partition(":")
    t = float(ts or 0)
    b64 = page.evaluate("([id, ts]) => window.PCNME.frames(id, ts, 0.95)", [sid, [t]])[0]
    d = OUT / "stills"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{sid}-{t:05.2f}.jpg"
    f.write_bytes(base64.b64decode(b64))
    print(f"  still → {f.relative_to(ROOT)}")


# ---- narration, captions -----------------------------------------------------------------------
def timeline(cfg: dict[str, Any]) -> list[tuple[dict[str, Any], float]]:
    out, t = [], 0.0
    for s in cfg["scenes"]:
        out.append((s, t))
        t += s["duration"]
    return out


def fmt(t: float, srt: bool = False) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if srt:
        return f"{int(h):02}:{int(m):02}:{int(s):02},{int(round((s % 1) * 1000)) % 1000:03}"
    return f"{int(m)}:{s:04.1f}"


def write_narration(cfg: dict[str, Any]) -> None:
    lines = [
        "# PCNME video — voiceover script",
        "",
        "Generated by render.py from script.yaml. Paste each part into ElevenLabs (or CapCut → Text → Text to speech),",
        "generate the audio, and place each clip at its start time in CapCut. Total characters (ElevenLabs counts these): "
        f"{sum(len(s.get('narration') or '') for s in cfg['scenes'])}.",
        "",
        "Full script in one piece (for generating a single audio file) is at the end.",
        "",
    ]
    for i, (s, t0) in enumerate(timeline(cfg), 1):
        if not s.get("narration"):
            continue
        need = words(s["narration"]) / WORDS_PER_SECOND
        lines += [f"## {i:02}. {s['id']} — starts at {fmt(t0)}, scene lasts {s['duration']:.1f} s (speech ≈ {need:.1f} s)", "", s["narration"].strip(), ""]
    lines += ["## Full script", "", "\n\n".join(s["narration"].strip() for s in cfg["scenes"] if s.get("narration")), ""]
    (OUT / "narration.md").write_text("\n".join(lines), encoding="utf-8")


def write_captions(cfg: dict[str, Any]) -> None:
    """Sentence-level subtitles, spread over each scene in proportion to their length."""
    cues, n = [], 1
    for s, t0 in timeline(cfg):
        textv = (s.get("narration") or "").strip()
        if not textv:
            continue
        sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", textv) if x.strip()]
        total = sum(words(x) for x in sentences)
        span = min(s["duration"] - 0.6, total / WORDS_PER_SECOND)
        start = t0 + 0.4
        for sent in sentences:
            d = span * words(sent) / total
            cues.append(f"{n}\n{fmt(start, True)} --> {fmt(start + d - 0.05, True)}\n{sent}\n")
            n += 1
            start += d
    (OUT / "captions.srt").write_text("\n".join(cues), encoding="utf-8")


def write_youtube(cfg: dict[str, Any]) -> None:
    """A ready-to-paste YouTube description with chapters (YouTube needs the first one at 0:00)."""
    # YouTube chapters must each last at least 10 s, so short scenes share a chapter with their neighbour
    names = {
        "hook": "The problem", "where": "Fog or cloud?", "twoways": "Two kinds of answers",
        "idea": "The idea: an optimiser teaches the agent", "learn": "Learning from examples",
        "live": "Live in every fog zone", "footage": "A real run", "results": "Results", "end": "Links",
    }
    chapters = [f"{fmt(t0).split('.')[0]} {names[s['id']]}" for s, t0 in timeline(cfg) if s["id"] in names]
    if chapters:
        chapters[0] = "0:00 " + chapters[0].split(" ", 1)[1]
    links = "\n".join(f"{l['label']}: {l['url']}" for l in cfg.get("links", []))
    a = cfg["author"]
    who = ", ".join(x for x in [a["name"], a.get("role"), a.get("affiliation")] if x)
    body = f"""# YouTube upload — copy and paste

Title (suggestion): {cfg['project']['name']}: teaching an AI to place a moving car's computing tasks

## Description

{cfg['project']['tagline']} {cfg['project']['name']} ({cfg['project']['full_name']}) answers it for every task
of every car: an optimiser (NSGA-II) plans offline and teaches a deep reinforcement-learning agent (D3QN),
which then decides live in every fog zone and keeps learning.

{who}{(chr(10) + a['supervisor']) if a.get('supervisor') else ''}

{links}

Chapters:
{chr(10).join(chapters)}

## Upload checklist

- Video: out/PCNME.mp4 (or your CapCut export with the voice)
- Thumbnail: out/thumbnail.jpg
- Subtitles: Subtitles → Add language → Upload file → "With timing" → out/captions.srt
  (they follow the script; if your voice runs at another pace, let YouTube sync them: "Without timing")
"""
    (OUT / "youtube.md").write_text(body, encoding="utf-8")


def write_thumbnail(page: Any, ffmpeg: str, scene: dict[str, Any]) -> None:
    """out/thumbnail.jpg: the finished title card, 1280x720 (YouTube's size)."""
    b64 = page.evaluate("([id, ts]) => window.PCNME.frames(id, ts, 0.95)", [scene["id"], [scene["duration"] - 1.0]])[0]
    big = TMP / "thumb.jpg"
    big.write_bytes(base64.b64decode(b64))
    run([ffmpeg, "-y", "-v", "error", "-i", str(big), "-vf", "scale=1280:720", "-q:v", "2", str(OUT / "thumbnail.jpg")])


# ---- main --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--script", default=str(HERE / "script.yaml"))
    ap.add_argument("--scene", action="append", help="render only this scene (repeatable); the video is still assembled")
    ap.add_argument("--still", action="append", help="write one frame, e.g. where:8.5 (no video is rendered)")
    ap.add_argument("--force", action="store_true", help="render every scene again")
    ap.add_argument("--no-music", action="store_true", help="skip the soundtrack")
    ap.add_argument("--chrome", action="store_true", help="use the installed Chrome instead of Playwright's Chromium")
    ap.add_argument("--refresh-data", action="store_true", help="rebuild data files from ../data")
    args = ap.parse_args()

    cfg = load_script(Path(args.script))
    ffmpeg = find_ffmpeg()
    OUT.mkdir(exist_ok=True)
    CLIPS.mkdir(parents=True, exist_ok=True)
    for s in cfg["scenes"]:
        if s.get("data"):
            prepare_training_data(s["data"], args.refresh_data)
        if s.get("footage"):
            extract_footage(ffmpeg, s, int(cfg["video"]["fps"]), 1600)
    (OUT / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    write_narration(cfg)
    write_captions(cfg)
    write_youtube(cfg)

    eng = engine_hash()
    cache_file = CLIPS / ".cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    clips: list[Path] = []
    todo: list[tuple[dict[str, Any], Path, str]] = []
    for i, s in enumerate(cfg["scenes"], 1):
        dst = CLIPS / f"{i:02}-{s['id']}.mp4"
        clips.append(dst)
        h = scene_hash(cfg, s, eng)
        wanted = args.scene is None or s["id"] in args.scene
        if wanted and (args.force or cache.get(dst.name) != h or not dst.exists()):
            todo.append((s, dst, h))
    # clips of scenes no longer in the script
    for old in CLIPS.glob("*.mp4"):
        if old not in clips:
            old.unlink()

    if todo or args.still:
        with serve(HERE) as base, browser_page(base, cfg, args.chrome) as (page, errors):
            if args.still:
                for spec in args.still:
                    write_still(page, cfg, spec)
                return
            for s, dst, h in todo:
                render_scene(page, errors, ffmpeg, cfg, s, dst)
                cache[dst.name] = h
                cache_file.write_text(json.dumps(cache, indent=1))
                if s["id"] == "title":
                    write_thumbnail(page, ffmpeg, s)
    else:
        print("  every scene is up to date")

    missing = [c.name for c in clips if not c.exists()]
    if missing:
        sys.exit(f"cannot assemble: missing clips {missing} (render them first)")
    lst = TMP / "concat.txt"
    lst.parent.mkdir(parents=True, exist_ok=True)
    lst.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in clips), encoding="utf-8")
    silent = OUT / "PCNME-silent.mp4"
    run([ffmpeg, "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(silent)])
    total = sum(s["duration"] for s in cfg["scenes"])
    print(f"  {silent.relative_to(ROOT)}  ({fmt(total)})")

    final = OUT / "PCNME.mp4"
    music_cfg = cfg.get("music", {})
    if args.no_music or not music_cfg.get("enabled", True):
        shutil.copyfile(silent, final)
    else:
        sys.path.insert(0, str(HERE))
        import music  # noqa: PLC0415 - local module, needs numpy only here

        wav = OUT / "music.wav"
        music.build(wav, [(s["id"], s["duration"]) for s in cfg["scenes"]], whooshes_on=music_cfg.get("whooshes", True))
        # a small copy for CapCut (the WAV itself is not kept in git)
        run([ffmpeg, "-y", "-v", "error", "-i", str(wav), "-c:a", "aac", "-b:a", "192k", str(OUT / "music.m4a")])
        vol = float(music_cfg.get("volume_db", 0))
        run([
            ffmpeg, "-y", "-v", "error", "-i", str(silent), "-i", str(wav), "-map", "0:v", "-map", "1:a",
            "-c:v", "copy", "-af", f"volume={vol}dB,loudnorm=I=-16:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "192k",
            "-ar", "48000", "-shortest", "-movflags", "+faststart", str(final),
        ])
    print(f"  {final.relative_to(ROOT)}  done")


if __name__ == "__main__":
    main()
