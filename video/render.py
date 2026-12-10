"""Render the PCNME explainer videos from script.yaml and lang/*.yaml.

Usage (from the repository root):

uv run --with playwright --with pyyaml --with numpy --with scipy --with imageio-ffmpeg python video/render.py

    ... render.py --only youtube-ar            only that video (repeatable)
    ... render.py --scene results              redraw only that scene (repeatable); videos are joined again
    ... render.py --still mobile-ar:where:8.5  write one frame to out/stills/ (no video is rendered)
    ... render.py --force                      redraw every scene
    ... render.py --voice                      add the spoken narration (ElevenLabs, voice.py) and, on the
                                               formats that ask for them, burnt-in captions
    ... render.py --no-music                   no soundtrack
    ... render.py --chrome                     use the installed Chrome instead of Playwright's Chromium

For every video in script.yaml → videos (named <format>-<lang>, e.g. youtube-en) it writes out/<name>/:

    PCNME-<name>.mp4       the finished video: soundtrack, and with --voice the narration (and captions)
    clips/NN-<scene>.mp4   the same, one silent clip per scene
    music.m4a              the soundtrack alone, timed to the clips
    narration.md           the narration script, scene by scene, with start times
    captions.srt           subtitles of the narration (with --voice: timed to the real voice)
    description.md         title, description (with chapters for YouTube) and links, ready to paste
    thumbnail.jpg          the title card (1280x720 for YouTube, 1080x1920 for phones)
    config.json            the merged settings the engine drew from

Only scenes whose words, timing, captions, colours, assets or drawing code changed are drawn again.
With --voice, voice/<name>/NN-<scene>.mp3 holds the spoken parts; only changed parts are sent to ElevenLabs.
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
TMP = OUT / "tmp"
BATCH = 15  # frames per round trip to the browser
FOOTAGE_WIDTH = 2400  # footage frames are kept at this width (sharp enough for the phone crops)


# ---- settings ----------------------------------------------------------------------------------
def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def known_scenes() -> set[str]:
    src = (HERE / "engine" / "scenes.js").read_text(encoding="utf-8")
    return set(re.findall(r"^  (\w+)\(ctx, t, env\)", src, re.M))


def words(textv: str) -> int:
    return len((textv or "").split())


def build_config(script: dict[str, Any], fmt: str, lang: str) -> dict[str, Any]:
    """One video's settings: script.yaml + lang/<lang>.yaml merged into what the engine reads."""
    if fmt not in script["formats"]:
        sys.exit(f"script.yaml: format '{fmt}' is not under formats")
    lp = HERE / "lang" / f"{lang}.yaml"
    if not lp.exists():
        sys.exit(f"missing {lp.relative_to(ROOT)}")
    L = load_yaml(lp)
    F = script["formats"][fmt]
    known = known_scenes()
    narr_key = F.get("narration", "narration")
    scenes = []
    for sid, dur in (F.get("scenes") or {}).items():
        if sid not in known:
            sys.exit(f"script.yaml: formats.{fmt}: unknown scene '{sid}' (known: {', '.join(sorted(known))})")
        S = (L.get("scenes") or {}).get(sid) or {}
        narration = (S.get(narr_key) if S.get(narr_key) is not None else S.get("narration")) or ""
        scenes.append(
            {
                "id": sid,
                "duration": float(dur),
                "text": S.get("text") or {},
                "narration": " ".join(narration.split()),
            }
        )
    theme_name = script.get("theme", "light")
    theme = (script.get("themes") or {}).get(theme_name)
    if not theme:
        sys.exit(f"script.yaml: theme '{theme_name}' is not under themes")
    link_labels = L.get("links") or {}
    links = []
    for key, url in (script.get("links") or {}).items():
        links.append(
            {
                "key": key,
                "label": link_labels.get(key, key),
                "url": url or link_labels.get(f"{key}_pending", ""),
                "pending": not url,
            }
        )
    assets = dict(script.get("assets") or {})
    return {
        "name": f"{fmt}-{lang}",
        "format": fmt,
        "lang_code": lang,
        "video": {"width": int(F["width"]), "height": int(F["height"]), **(script.get("video") or {})},
        "theme": theme,
        "lang": {k: v for k, v in L.items() if k != "scenes"},
        "photo": script.get("photo") or {},
        "links": links,
        "results": script.get("results") or {},
        "music": script.get("music") or {},
        "assets": assets,
        "scenes": scenes,
        "captions_on": bool(F.get("captions", False)),
    }


def check_narration(cfg: dict[str, Any]) -> None:
    wps = float(cfg["lang"].get("words_per_second", 2.6))
    for s in cfg["scenes"]:
        need = words(s["narration"]) / wps + 0.8
        if s["narration"] and need > s["duration"]:
            print(
                f"  note: {cfg['name']} '{s['id']}': the narration needs about {need:.1f} s, "
                f"the scene lasts {s['duration']:.1f} s"
            )


# ---- data and footage --------------------------------------------------------------------------
def prepare_training_data(rel: str, refresh: bool) -> None:
    """The on-time share per training episode, PCNME vs the same network from scratch (scenario S3)."""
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
    dst.write_text(
        json.dumps({"source": "data/vfc/train/S3-*/episodes.csv (on_time)", **series}), encoding="utf-8"
    )


def extract_footage(ffmpeg: str, rel: str, fps: int) -> dict[str, Any] | None:
    src = HERE / rel
    if not src.exists():
        print(f"  note: {rel} not found; the footage scene shows an empty window (run capture_viewer.py)")
        return None
    d = TMP / "footage"
    stamp = d / ".source"
    key = f"{src.stat().st_size}:{src.stat().st_mtime_ns}:{fps}:{FOOTAGE_WIDTH}"
    if not (stamp.exists() and stamp.read_text() == key):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
        run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                str(src),
                "-vf",
                f"fps={fps},scale={FOOTAGE_WIDTH}:-2",
                "-q:v",
                "2",
                str(d / "f%05d.jpg"),
            ]
        )
        stamp.write_text(key)
    geo_path = src.with_suffix(".json")
    return {
        "frames": {"dir": d.relative_to(HERE).as_posix(), "count": len(list(d.glob("f*.jpg"))), "fps": fps},
        "geometry": json.loads(geo_path.read_text(encoding="utf-8")) if geo_path.exists() else None,
    }


# ---- tools -------------------------------------------------------------------------------------
def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    with contextlib.suppress(ImportError):
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    sys.exit(
        "ffmpeg not found: install it (winget install ffmpeg) "
        "or add `--with imageio-ffmpeg` to the uv command"
    )


def run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        sys.exit(f"command failed ({res.returncode}): {' '.join(cmd[:6])} …\n{res.stderr[-2000:]}")


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args: Any) -> None:
        pass

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


@contextlib.contextmanager
def serve(directory: Path):
    httpd = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(QuietHandler, directory=str(directory))
    )
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
    finally:
        httpd.shutdown()


@contextlib.contextmanager
def browser(base: str, use_chrome: bool):
    from playwright.sync_api import Error as PlaywrightError
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        try:
            b = p.chromium.launch(channel="chrome") if use_chrome else p.chromium.launch()
        except PlaywrightError:
            if use_chrome:
                raise
            print("  Playwright's Chromium is missing; using the installed Chrome")
            b = p.chromium.launch(channel="chrome")
        page = b.new_page(viewport={"width": 1920, "height": 1920})
        errors: list[str] = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{base}/engine/index.html")
        page.wait_for_function("window.PCNME !== undefined")
        try:
            yield page, errors
        finally:
            b.close()


def load_video(page: Any, errors: list[str], cfg: dict[str, Any]) -> None:
    page.evaluate("cfg => window.PCNME.load(cfg)", cfg)
    if errors:
        sys.exit(f"engine error: {errors[0]}")


# ---- rendering ---------------------------------------------------------------------------------
def engine_hash() -> str:
    h = hashlib.sha256()
    for f in sorted((HERE / "engine").glob("*.js")):
        h.update(f.read_bytes())
    return h.hexdigest()


def scene_hash(cfg: dict[str, Any], scene: dict[str, Any], eng: str) -> str:
    """Everything that can change a scene's pixels."""
    parts = {k: cfg[k] for k in ("video", "theme", "photo", "links", "results", "assets")}
    parts["caption_style"] = cfg.get("caption_style") if scene.get("captions") else None
    parts["lang"] = {
        k: v for k, v in cfg["lang"].items() if k not in ("description", "words_per_second")
    }  # text only
    parts.update(engine=eng, scene={k: v for k, v in scene.items() if k != "narration"})
    h = hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode())
    for rel in [cfg["photo"].get("file"), cfg["assets"].get("training_data"), cfg["assets"].get("footage")]:
        if rel and (HERE / rel).exists():
            h.update((HERE / rel).read_bytes())
    return h.hexdigest()[:16]


def render_scene(
    page: Any, errors: list[str], ffmpeg: str, cfg: dict[str, Any], scene: dict[str, Any], dst: Path
) -> None:
    v = cfg["video"]
    fps, n = int(v["fps"]), round(scene["duration"] * v["fps"])
    tmp = dst.with_name(dst.stem + ".part.mp4")  # still ends in .mp4; renamed only when ffmpeg succeeds
    cmd = [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "image2pipe",
        "-framerate",
        str(fps),
        "-c:v",
        "mjpeg",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(v.get("crf", 20)),
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(fps),
        "-g",
        str(fps * 2),
        "-movflags",
        "+faststart",
        str(tmp),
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
            print(
                f"\r  {cfg['name']:<11} {scene['id']:<10} {min(n, start + BATCH):>4}/{n}", end="", flush=True
            )
    finally:
        proc.stdin.close()
        err = proc.stderr.read().decode() if proc.stderr else ""
        code = proc.wait()
    print()
    if code != 0:
        tmp.unlink(missing_ok=True)
        sys.exit(f"ffmpeg failed on '{scene['id']}': {err[-1500:]}")
    tmp.replace(dst)


def frame_jpeg(page: Any, scene_id: str, t: float) -> bytes:
    return base64.b64decode(
        page.evaluate("([id, ts]) => window.PCNME.frames(id, ts, 0.95)", [scene_id, [t]])[0]
    )


def write_thumbnail(page: Any, ffmpeg: str, cfg: dict[str, Any], out: Path) -> None:
    title = next((s for s in cfg["scenes"] if s["id"] == "title"), cfg["scenes"][0])
    big = TMP / f"thumb-{cfg['name']}.jpg"
    big.write_bytes(frame_jpeg(page, title["id"], max(0.0, title["duration"] - 1.0)))
    size = "1280:720" if cfg["video"]["width"] > cfg["video"]["height"] else "1080:1920"
    run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(big),
            "-vf",
            f"scale={size}",
            "-q:v",
            "2",
            str(out / "thumbnail.jpg"),
        ]
    )


# ---- narration, captions, description -----------------------------------------------------------
def timeline(cfg: dict[str, Any]) -> list[tuple[dict[str, Any], float]]:
    out, t = [], 0.0
    for s in cfg["scenes"]:
        out.append((s, t))
        t += s["duration"]
    return out


def fmt_time(t: float, srt: bool = False) -> str:
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    if srt:
        ms = round(t * 1000) % 1000
        return f"{int(h):02}:{int(m):02}:{int(s):02},{ms:03}"
    return f"{int(m)}:{s:04.1f}"


def write_narration(cfg: dict[str, Any], out: Path) -> None:
    wps = float(cfg["lang"].get("words_per_second", 2.6))
    total_chars = sum(len(s["narration"]) for s in cfg["scenes"])
    lines = [
        f"# PCNME video ({cfg['name']}): voiceover script",
        "",
        "Generated by render.py from lang/"
        + cfg["lang_code"]
        + ".yaml. render.py --voice speaks each part with",
        "ElevenLabs (voice/" + cfg["name"] + "/) and places it at its scene's start + voice.lead_in.",
        f"Characters in all (ElevenLabs counts these): {total_chars}.",
        "",
    ]
    for i, (s, t0) in enumerate(timeline(cfg), 1):
        if not s["narration"]:
            continue
        need = words(s["narration"]) / wps
        lines += [
            f"## {i:02}. {s['id']}: starts at {fmt_time(t0)}, scene lasts {s['duration']:.1f} s "
            f"(speech ≈ {need:.1f} s)",
            "",
            s["narration"],
            "",
        ]
    lines += [
        "## The whole script in one piece",
        "",
        "\n\n".join(s["narration"] for s in cfg["scenes"] if s["narration"]),
        "",
    ]
    (out / "narration.md").write_text("\n".join(lines), encoding="utf-8")


def write_captions(
    cfg: dict[str, Any], out: Path, voiced: dict[str, list[dict[str, Any]]] | None = None
) -> None:
    """Subtitles. With the voice: its measured timing (voiced: scene -> cues in scene time). Without:
    sentences spread over each scene by an estimated speaking rate."""
    wps = float(cfg["lang"].get("words_per_second", 2.6))
    cues, n = [], 1
    if voiced is not None:
        for s, t0 in timeline(cfg):
            for c in voiced.get(s["id"], []):
                cues.append(
                    f"{n}\n{fmt_time(t0 + c['start'], True)} --> "
                    f"{fmt_time(t0 + c['end'] - 0.05, True)}\n{c['text']}\n"
                )
                n += 1
        (out / "captions.srt").write_text("\n".join(cues), encoding="utf-8")
        return
    for s, t0 in timeline(cfg):
        textv = s["narration"]
        if not textv:
            continue
        sentences = [x.strip() for x in re.split(r"(?<=[.!?؟])\s+", textv) if x.strip()]
        total = sum(words(x) for x in sentences)
        span = min(s["duration"] - 0.6, total / wps)
        start = t0 + 0.4
        for sent in sentences:
            d = span * words(sent) / total
            cues.append(f"{n}\n{fmt_time(start, True)} --> {fmt_time(start + d - 0.05, True)}\n{sent}\n")
            n += 1
            start += d
    (out / "captions.srt").write_text("\n".join(cues), encoding="utf-8")


def write_description(cfg: dict[str, Any], out: Path) -> None:
    L = cfg["lang"]
    D = L.get("description") or {}
    a = L["author"]
    who = " · ".join(x for x in [a.get("name"), a.get("role"), a.get("affiliation")] if x)
    parts = [
        f"# {cfg['name']}",
        "",
        "## Title",
        "",
        D.get("title", ""),
        "",
        "## Description",
        "",
        " ".join((D.get("body") or "").split()),
        "",
        who,
    ]
    if a.get("supervisor"):
        parts.append(a["supervisor"])
    parts += ["", f"{D.get('links', 'Links')}:"]
    parts += [
        f"{lk['label']}: {'(add the link here)' if lk.get('pending') else lk['url']}" for lk in cfg["links"]
    ]
    titles = D.get("chapter_titles") or {}
    if cfg["video"]["width"] > cfg["video"]["height"] and titles:
        # YouTube chapters: the first at 0:00, each at least 10 s, at least 3
        chapters, last = [], -99.0
        for s, t0 in timeline(cfg):
            if s["id"] in titles and t0 - last >= 10:
                chapters.append((t0, titles[s["id"]]))
                last = t0
        if chapters:
            chapters[0] = (0.0, chapters[0][1])
            parts += ["", f"{D.get('chapters', 'Chapters')}:"]
            parts += [f"{int(t0 // 60)}:{int(t0 % 60):02d} {name}" for t0, name in chapters]
    parts += [
        "",
        "## Upload checklist",
        "",
        f"- Video: PCNME-{cfg['name']}.mp4 (rendered with --voice)",
        "- Thumbnail: thumbnail.jpg",
        "- Subtitles: captions.srt (YouTube → Subtitles → Upload file → With timing; if your voice runs at "
        "another",
        "  pace, choose Without timing and let YouTube align the text)",
        "- Check every link above before posting: the paper and the public code exist only after "
        "publication.",
        "",
    ]
    (out / "description.md").write_text("\n".join(parts), encoding="utf-8")


# ---- voice -------------------------------------------------------------------------------------
def prepare_voice(
    script: dict[str, Any], videos: list[dict[str, Any]], ffmpeg: str
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Speak every part that changed, lengthen the scenes a part does not fit, attach the caption cues.
    Returns the (possibly rebuilt) video settings and, per video, its parts and cues."""
    sys.path.insert(0, str(HERE))
    import voice

    vcfg = script.get("voice") or {}
    jobs = {cfg["name"]: voice.plan(cfg, vcfg) for cfg in videos}
    n = sum(voice.chars_to_send(j) for j in jobs.values())
    print(f"  voice: {n} characters to send to ElevenLabs" + ("" if n else " (every part is cached)"))
    parts = {cfg["name"]: voice.prepare(ffmpeg, cfg, jobs[cfg["name"]]) for cfg in videos}
    lead, tail = float(vcfg.get("lead_in", 0.4)), float(vcfg.get("tail", 0.6))
    grow: dict[str, dict[str, float]] = {}
    for cfg in videos:
        for sid, v in voice.needed_lengths(cfg, parts[cfg["name"]], tail).items():
            f = grow.setdefault(cfg["format"], {})
            f[sid] = max(f.get(sid, 0.0), v)
    if grow:
        for fmt, new in grow.items():
            old = script["formats"][fmt]["scenes"]
            for sid, v in new.items():
                print(
                    f"  voice: script.yaml formats.{fmt}.{sid}: {old[sid]:g} s -> {v:g} s "
                    "(the voice part is longer)"
                )
            voice.update_lengths(HERE / "script.yaml", fmt, new)
            old.update(new)
        videos = [build_config(script, cfg["format"], cfg["lang_code"]) for cfg in videos]
    cap = vcfg.get("captions") or {}
    out = {}
    for cfg in videos:
        cues = {}
        for s in cfg["scenes"]:
            p = parts[cfg["name"]].get(s["id"])
            if p:
                cues[s["id"]] = voice.cues(s, p, lead, int(cap.get("max_chars", 70)))
                if cfg["captions_on"]:
                    s["captions"] = cues[s["id"]]
        if cfg["captions_on"]:
            cfg["caption_style"] = {"size": cap.get("size", 44), "y": cap.get("y", 0.79)}
        out[cfg["name"]] = {"parts": parts[cfg["name"]], "cues": cues}
    return videos, out


def mix_voice(
    script: dict[str, Any],
    cfg: dict[str, Any],
    v: dict[str, Any],
    silent: Path,
    final: Path,
    out: Path,
    ffmpeg: str,
    music_on: bool,
) -> None:
    """The music ducked under the voice, then the loudness target; music.m4a stays the music alone."""
    import music
    import voice

    vcfg = script.get("voice") or {}
    m = vcfg.get("mix") or {}
    total = sum(s["duration"] for s in cfg["scenes"])
    vw = TMP / f"voice-{cfg['name']}.wav"
    voice.write_wav(vw, voice.voice_track(ffmpeg, cfg, v["parts"], float(vcfg.get("lead_in", 0.4)), total))
    mw = TMP / f"music-{cfg['name']}.wav"
    music_db = float(m.get("music_db", -3))
    if music_on:
        mc = cfg["music"]
        music.build(
            mw,
            [(s["id"], s["duration"]) for s in cfg["scenes"]],
            whooshes_on=mc.get("whooshes", True),
            moods=mc.get("moods"),
        )
        run(
            [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(mw),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(out / "music.m4a"),
            ]
        )
    else:
        voice.write_wav(mw, voice.np.zeros(int(total * voice.SR), dtype="float32"))
        music_db = -90.0
    voice.mix(
        ffmpeg,
        silent,
        mw,
        vw,
        final,
        music_db,
        float(m.get("voice_db", 0)),
        m.get("duck") or {},
        float(m.get("loudness_lufs", -14)),
    )


# ---- main --------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", action="append", help="render only this video, e.g. youtube-ar (repeatable)")
    ap.add_argument("--scene", action="append", help="redraw only this scene (repeatable)")
    ap.add_argument(
        "--still", action="append", help="one frame: <video>:<scene>:<seconds>, e.g. mobile-ar:where:8.5"
    )
    ap.add_argument("--force", action="store_true", help="redraw every scene")
    ap.add_argument(
        "--voice", action="store_true", help="speak the narration (ElevenLabs) and burn in captions"
    )
    ap.add_argument("--no-music", action="store_true", help="no soundtrack")
    ap.add_argument(
        "--chrome", action="store_true", help="use the installed Chrome instead of Playwright's Chromium"
    )
    ap.add_argument("--refresh-data", action="store_true", help="rebuild data files from ../data")
    args = ap.parse_args()

    script = load_yaml(HERE / "script.yaml")
    fps = int((script.get("video") or {}).get("fps", 30))
    ffmpeg = find_ffmpeg()
    OUT.mkdir(exist_ok=True)
    TMP.mkdir(exist_ok=True)

    assets = script.setdefault("assets", {})
    if assets.get("training"):
        prepare_training_data(assets["training"], args.refresh_data)
        assets["training_data"] = assets["training"]
    if assets.get("footage"):
        f = extract_footage(ffmpeg, assets["footage"], fps)
        if f:
            assets["footage_frames"], assets["footage_geometry"] = f["frames"], f["geometry"]

    videos = [build_config(script, v["format"], v["lang"]) for v in script.get("videos") or []]
    if args.still:
        wanted = {s.split(":")[0] for s in args.still}
        all_names = {f"{fm}-{lg}" for fm in script["formats"] for lg in ("en", "ar")}
        for name in wanted - {v["name"] for v in videos}:
            if name in all_names:
                fm, lg = name.split("-")
                videos.append(build_config(script, fm, lg))
        videos = [v for v in videos if v["name"] in wanted]
    elif args.only:
        videos = [v for v in videos if v["name"] in args.only]
        missing = set(args.only) - {v["name"] for v in videos}
        if missing:
            sys.exit(f"not in script.yaml → videos: {', '.join(sorted(missing))}")
    if not videos:
        sys.exit("no video to render")
    voiced: dict[str, dict[str, Any]] = {}
    if args.voice:
        videos, voiced = prepare_voice(script, videos, ffmpeg)

    eng = engine_hash()
    with serve(HERE) as base, browser(base, args.chrome) as (page, errors):
        if args.still:
            d = OUT / "stills"
            d.mkdir(parents=True, exist_ok=True)
            for spec in args.still:
                name, sid, ts = [*spec.split(":"), "0"][:3]
                cfg = next(v for v in videos if v["name"] == name)
                if not any(s["id"] == sid for s in cfg["scenes"]):
                    # preview a scene that this format does not use yet, with its YouTube length
                    yt = build_config(script, "youtube", cfg["lang_code"])
                    extra = next((s for s in yt["scenes"] if s["id"] == sid), None)
                    if extra is None:
                        sys.exit(f"unknown scene '{sid}'")
                    cfg = {**cfg, "scenes": cfg["scenes"] + [extra]}
                load_video(page, errors, cfg)
                f = d / f"{name}-{sid}-{float(ts):05.2f}.jpg"
                f.write_bytes(frame_jpeg(page, sid, float(ts)))
                if errors:
                    sys.exit(f"engine error: {errors[0]}")
                print(f"  still → {f.relative_to(ROOT)}")
            return
        for cfg in videos:
            out = OUT / cfg["name"]
            clips = out / "clips"
            clips.mkdir(parents=True, exist_ok=True)
            check_narration(cfg)
            (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
            write_narration(cfg, out)
            write_captions(cfg, out, voiced[cfg["name"]]["cues"] if cfg["name"] in voiced else None)
            write_description(cfg, out)
            cache_file = clips / ".cache.json"
            cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
            files, todo = [], []
            for i, s in enumerate(cfg["scenes"], 1):
                dst = clips / f"{i:02}-{s['id']}.mp4"
                files.append(dst)
                h = scene_hash(cfg, s, eng)
                if (args.scene is None or s["id"] in args.scene) and (
                    args.force or cache.get(dst.name) != h or not dst.exists()
                ):
                    todo.append((s, dst, h))
            for old in clips.glob("*.mp4"):
                if old not in files:
                    old.unlink()
            if todo or not (out / "thumbnail.jpg").exists():
                load_video(page, errors, cfg)
            for s, dst, h in todo:
                render_scene(page, errors, ffmpeg, cfg, s, dst)
                cache[dst.name] = h
                cache_file.write_text(json.dumps(cache, indent=1))
            if any(s["id"] == "title" for s, _, _ in todo) or not (out / "thumbnail.jpg").exists():
                write_thumbnail(page, ffmpeg, cfg, out)
            if not todo:
                print(f"  {cfg['name']}: every scene is up to date")
            missing = [c.name for c in files if not c.exists()]
            if missing:
                sys.exit(f"{cfg['name']}: cannot join, missing clips {missing}")
            lst = TMP / f"concat-{cfg['name']}.txt"
            lst.write_text("".join(f"file '{c.resolve().as_posix()}'\n" for c in files), encoding="utf-8")
            silent = TMP / f"silent-{cfg['name']}.mp4"
            run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(lst),
                    "-c",
                    "copy",
                    str(silent),
                ]
            )
            final = out / f"PCNME-{cfg['name']}.mp4"
            music_cfg = cfg["music"]
            if cfg["name"] in voiced:
                mix_voice(
                    script,
                    cfg,
                    voiced[cfg["name"]],
                    silent,
                    final,
                    out,
                    ffmpeg,
                    music_on=not args.no_music and music_cfg.get("enabled", True),
                )
            elif args.no_music or not music_cfg.get("enabled", True):
                run(
                    [
                        ffmpeg,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(silent),
                        "-c",
                        "copy",
                        "-movflags",
                        "+faststart",
                        str(final),
                    ]
                )
            else:
                sys.path.insert(0, str(HERE))
                import music

                wav = TMP / f"music-{cfg['name']}.wav"
                music.build(
                    wav,
                    [(s["id"], s["duration"]) for s in cfg["scenes"]],
                    whooshes_on=music_cfg.get("whooshes", True),
                    moods=music_cfg.get("moods"),
                )
                run(
                    [
                        ffmpeg,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(wav),
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        str(out / "music.m4a"),
                    ]
                )
                vol = float(music_cfg.get("volume_db", 0))
                run(
                    [
                        ffmpeg,
                        "-y",
                        "-v",
                        "error",
                        "-i",
                        str(silent),
                        "-i",
                        str(wav),
                        "-map",
                        "0:v",
                        "-map",
                        "1:a",
                        "-c:v",
                        "copy",
                        "-af",
                        f"volume={vol}dB,loudnorm=I=-16:TP=-1.5:LRA=11",
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                        "-ar",
                        "48000",
                        "-shortest",
                        "-movflags",
                        "+faststart",
                        str(final),
                    ]
                )
            total = sum(s["duration"] for s in cfg["scenes"])
            print(f"  {final.relative_to(ROOT)}  ({fmt_time(total)})")


if __name__ == "__main__":
    main()
