"""Spoken narration for the videos: ElevenLabs text to speech, a cache, timing, captions and the final mix.

render.py --voice calls this module. For every scene of a video it speaks that scene's narration (the
format's narration key) with the voice, model and settings of the video's language (script.yaml → voice),
and keeps each part as voice/<video>/<NN>-<scene>.mp3. voice/<video>/parts.json records the hash of
(text, voice, model, settings, output format) and the measured length of every part, so the API is called
only for a part whose hash changed.

The API key is read from the environment variable ELEVENLABS_API_KEY only.
API: POST https://api.elevenlabs.io/v1/text-to-speech/{voice_id} (docs: elevenlabs.io/docs/api-reference).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
VOICE = HERE / "voice"
API = "https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format={fmt}"
SR = 44100


# ---- settings ----------------------------------------------------------------------------------
def lang_voice(vcfg: dict[str, Any], lang: str) -> dict[str, Any]:
    """The voice of one language, with the shared model and format filled in."""
    v = (vcfg.get("languages") or {}).get(lang)
    if not v or not v.get("voice_id"):
        sys.exit(f"script.yaml: voice.languages.{lang}.voice_id is missing")
    return {
        "voice_id": v["voice_id"],
        "model_id": v.get("model_id", vcfg.get("model_id", "eleven_multilingual_v2")),
        "output_format": vcfg.get("output_format", "mp3_44100_128"),
        "voice_settings": v.get("settings") or {},
    }


def part_hash(text: str, v: dict[str, Any]) -> str:
    key = {"text": text, **v}
    return hashlib.sha256(json.dumps(key, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


# ---- the parts ---------------------------------------------------------------------------------
def plan(cfg: dict[str, Any], vcfg: dict[str, Any]) -> list[dict[str, Any]]:
    """One entry per scene with narration: where its mp3 goes, its hash, whether it must be generated."""
    v = lang_voice(vcfg, cfg["lang_code"])
    d = VOICE / cfg["name"]
    index = json.loads((d / "parts.json").read_text(encoding="utf-8")) if (d / "parts.json").exists() else {}
    jobs = []
    for i, s in enumerate(cfg["scenes"], 1):
        if not s["narration"]:
            continue
        h = part_hash(s["narration"], v)
        path = d / f"{i:02}-{s['id']}.mp3"
        old = index.get(path.name)
        # the same speech may sit under another name after scenes were reordered
        moved = next((n for n, e in index.items() if e.get("hash") == h and (d / n).exists()), None)
        jobs.append(
            {
                "scene": s["id"],
                "path": path,
                "hash": h,
                "text": s["narration"],
                "voice": v,
                "cached": bool(old and old.get("hash") == h and path.exists()),
                "moved_from": moved,
            }
        )
    return jobs


def chars_to_send(jobs: list[dict[str, Any]]) -> int:
    return sum(len(j["text"]) for j in jobs if not j["cached"] and not j["moved_from"])


def speak(text: str, v: dict[str, Any], dst: Path) -> None:
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        sys.exit(
            'ELEVENLABS_API_KEY is not set (Windows: setx ELEVENLABS_API_KEY "...", then open a new terminal)'
        )
    body = {"text": text, "model_id": v["model_id"], "voice_settings": v["voice_settings"]}
    req = urllib.request.Request(
        API.format(voice_id=v["voice_id"], fmt=v["output_format"]),
        data=json.dumps(body).encode(),
        headers={"xi-api-key": key, "Content-Type": "application/json", "Accept": "audio/mpeg"},
    )
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            audio = r.read()
    except urllib.error.HTTPError as e:
        sys.exit(
            f"ElevenLabs refused '{dst.name}' (HTTP {e.code}): {e.read().decode(errors='replace')[:500]}"
        )
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(audio)
    tmp.replace(dst)


def decode(ffmpeg: str, path: Path) -> np.ndarray:
    """A file as mono float samples at SR."""
    res = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(res.stdout, dtype=np.float32)


def speech_span(x: np.ndarray, floor_db: float = -45.0) -> tuple[float, float]:
    """First and last moment above the silence floor (ElevenLabs adds a little silence at both ends)."""
    win = SR // 100
    n = len(x) // win
    if n == 0:
        return 0.0, 0.0
    rms = np.sqrt(np.mean(x[: n * win].reshape(n, win) ** 2, axis=1) + 1e-12)
    loud = np.nonzero(20 * np.log10(rms) > floor_db)[0]
    if len(loud) == 0:
        return 0.0, 0.0
    return float(loud[0]) / 100, float(loud[-1] + 1) / 100


def prepare(ffmpeg: str, cfg: dict[str, Any], jobs: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Generate the parts that changed, measure every part; returns {scene: {file, length, speech}}."""
    d = VOICE / cfg["name"]
    d.mkdir(parents=True, exist_ok=True)
    index_file = d / "parts.json"
    index = json.loads(index_file.read_text(encoding="utf-8")) if index_file.exists() else {}
    for j in jobs:
        if not j["cached"]:
            if j["moved_from"] and j["moved_from"] != j["path"].name:
                (d / j["moved_from"]).replace(j["path"])
                index[j["path"].name] = index.pop(j["moved_from"])
            elif not j["moved_from"]:
                print(f"  voice {cfg['name']:<11} {j['scene']:<10} {len(j['text']):>4} characters")
                speak(j["text"], j["voice"], j["path"])
        x = decode(ffmpeg, j["path"])
        a, b = speech_span(x)
        index[j["path"].name] = {
            "hash": j["hash"],
            "scene": j["scene"],
            "seconds": round(len(x) / SR, 3),
            "speech": [round(a, 3), round(b, 3)],
            "text": j["text"],
        }
    keep = {j["path"].name for j in jobs}
    for name in list(index):
        if name not in keep:
            (d / name).unlink(missing_ok=True)
            index.pop(name)
    index_file.write_text(
        json.dumps(dict(sorted(index.items())), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        e["scene"]: {"file": d / n, "length": e["seconds"], "speech": e["speech"]} for n, e in index.items()
    }


# ---- timing ------------------------------------------------------------------------------------
def needed_lengths(cfg: dict[str, Any], parts: dict[str, dict[str, Any]], tail: float) -> dict[str, float]:
    """Scenes whose part does not fit: {scene: new length}. A part fits when it is no longer than its scene
    minus `tail`; a longer part lengthens the scene by the difference, rounded up to 0.5 s."""
    out = {}
    for s in cfg["scenes"]:
        p = parts.get(s["id"])
        if p and p["length"] > s["duration"] - tail:
            out[s["id"]] = s["duration"] + math.ceil((p["length"] - (s["duration"] - tail)) * 2) / 2
    return out


def update_lengths(script_path: Path, fmt: str, new: dict[str, float]) -> None:
    """Write new scene lengths into script.yaml under formats.<fmt>.scenes, keeping the comments."""
    lines = script_path.read_text(encoding="utf-8").split("\n")
    in_fmt = in_scenes = False
    for i, line in enumerate(lines):
        if re.match(r"^  \w", line):
            in_fmt, in_scenes = line.strip() == f"{fmt}:" or line.strip().startswith(f"{fmt}:"), False
        elif in_fmt and re.match(r"^    scenes:", line):
            in_scenes = True
        elif in_scenes and re.match(r"^    \w", line):
            in_scenes = False
        elif in_scenes:
            m = re.match(r"^(      (\w+): )([\d.]+)(.*)$", line)
            if m and m.group(2) in new:
                v = new[m.group(2)]
                lines[i] = f"{m.group(1)}{v:g}{m.group(4)}"
    script_path.write_text("\n".join(lines), encoding="utf-8", newline="\n")


# ---- captions ----------------------------------------------------------------------------------
def chunks(textv: str, max_chars: int) -> list[str]:
    """Sentences, and long sentences split at word boundaries, so that each piece fits two caption lines."""
    out = []
    for sent in [x.strip() for x in re.split(r"(?<=[.!?؟])\s+", textv) if x.strip()]:
        if len(sent) <= max_chars:
            out.append(sent)
            continue
        n = math.ceil(len(sent) / max_chars)
        target = len(sent) / n
        words, cur = sent.split(), ""
        for w in words:
            # prefer breaking after a comma or colon once the piece is long enough
            if cur and (
                len(cur) + 1 + len(w) > max_chars or (len(cur) >= target * 0.8 and cur[-1] in ",،:;")
            ):
                out.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}" if cur else w
        if cur:
            out.append(cur)
    return out


def cues(scene: dict[str, Any], part: dict[str, Any], lead: float, max_chars: int) -> list[dict[str, Any]]:
    """Caption cues of one scene, in scene time: the measured speech span shared by character count."""
    pieces = chunks(scene["narration"], max_chars)
    a, b = part["speech"]
    t, span, total = lead + a, b - a, sum(len(p) for p in pieces)
    out = []
    for p in pieces:
        d = span * len(p) / total
        out.append({"text": p, "start": round(t, 3), "end": round(t + d, 3)})
        t += d
    # hold each cue until the next begins (no flicker), the last one a moment past the speech
    for c, nxt in itertools.pairwise(out):
        c["end"] = nxt["start"]
    if out:
        out[-1]["end"] = round(min(out[-1]["end"] + 0.5, scene["duration"] - 0.3), 3)
    return out


# ---- the mix -----------------------------------------------------------------------------------
def voice_track(
    ffmpeg: str, cfg: dict[str, Any], parts: dict[str, dict[str, Any]], lead: float, total: float
) -> np.ndarray:
    """All parts on one mono track, each at its scene's start + lead."""
    track = np.zeros(math.ceil(total * SR) + SR, dtype=np.float32)
    t0 = 0.0
    for s in cfg["scenes"]:
        p = parts.get(s["id"])
        if p:
            x = decode(ffmpeg, p["file"])
            i = round((t0 + lead) * SR)
            track[i : i + len(x)] += x[: max(0, len(track) - i)]
        t0 += s["duration"]
    return track[: round(total * SR)]


def write_wav(path: Path, x: np.ndarray) -> None:
    import wave

    y = np.clip(x, -1, 1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((y * 32767).astype("<i2").tobytes())


def mix_filter(
    music_db: float, voice_db: float, duck: dict[str, Any], lufs: float, measured: dict[str, str] | None
) -> str:
    """ffmpeg filter: music ducked under the voice by a sidechain compressor, then the loudness target.
    Inputs: [1:a] music, [2:a] voice. With `measured` (first loudnorm pass) the second pass is linear."""
    sc = (
        f"threshold={duck['threshold']}:ratio={duck['ratio']}:attack={duck['attack_ms']}:"
        f"release={duck['release_ms']}:knee=4:link=maximum:detection=rms"
    )
    norm = f"loudnorm=I={lufs}:TP=-1.5:LRA=11"
    if measured:
        norm += (
            f":measured_I={measured['input_i']}:measured_TP={measured['input_tp']}:measured_LRA={measured['input_lra']}"
            f":measured_thresh={measured['input_thresh']}:offset={measured['target_offset']}:linear=true"
        )
    return (
        f"[1:a]volume={music_db}dB,aformat=channel_layouts=stereo[m];"
        f"[2:a]volume={voice_db}dB,aformat=channel_layouts=stereo,asplit=2[v][vsc];"
        f"[m][vsc]sidechaincompress={sc}[md];"
        f"[md][v]amix=inputs=2:normalize=0:duration=first,{norm},aresample=48000[a]"
    )


def mix(
    ffmpeg: str,
    silent: Path,
    music_wav: Path,
    voice_wav: Path,
    final: Path,
    music_db: float,
    voice_db: float,
    duck: dict[str, Any],
    lufs: float,
) -> None:
    """Two-pass loudness: measure, then apply linearly, so the ducking is not undone by loudnorm."""
    probe = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(silent),
            "-i",
            str(music_wav),
            "-i",
            str(voice_wav),
            "-filter_complex",
            mix_filter(music_db, voice_db, duck, lufs, None).replace(
                ",aresample=48000[a]", ":print_format=json[a]"
            ),
            "-map",
            "[a]",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", probe.stderr)
    if probe.returncode != 0 or not m:
        sys.exit(f"loudness pass failed: {probe.stderr[-1500:]}")
    measured = json.loads(m.group(0))
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-v",
            "error",
            "-i",
            str(silent),
            "-i",
            str(music_wav),
            "-i",
            str(voice_wav),
            "-filter_complex",
            mix_filter(music_db, voice_db, duck, lufs, measured),
            "-map",
            "0:v",
            "-map",
            "[a]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(final),
        ],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        sys.exit(f"mix failed: {res.stderr[-1500:]}")
