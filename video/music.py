"""Generate the video's soundtrack: a calm electronic score that follows the story, plus soft sweeps at
scene changes. Pure synthesis (numpy + scipy), no samples, so the music is original and free to publish.

render.py calls build() with the scene timings. On its own:

    uv run --with numpy --with scipy --with pyyaml python video/music.py youtube

writes video/out/music-youtube.wav.

The story has five moods, chosen per scene in script.yaml → music.moods (MOODS below is the fallback): calm
while the problem is explained, a lift at the idea, a steady build through "how it works", the fullest part on
the results, and a resolving outro.
"""

from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 44100
BPM = 92.0
BEAT = 60.0 / BPM
BAR = 4 * BEAT

# A minor: Am – F – C – G, two bars each (MIDI notes, root first)
CHORDS = [
    [57, 60, 64, 67],  # Am7 (A C E G)
    [53, 57, 60, 64],  # Fmaj7 (F A C E)
    [48, 52, 55, 59],  # Cmaj7 (C E G B)
    [55, 59, 62, 65],  # G7 (G B D F)
]

MOODS = {
    "calm": {"title", "hook", "deadline", "where", "harder", "twoways"},
    "lift": {"idea"},
    "build": {"offline", "learn", "live"},
    "full": {"footage", "results", "coldstart"},
    "outro": {"scope", "end"},
}
# per mood: pad, arp, bass, kick, hat levels and the arp's octave
LEVELS = {
    "calm": dict(pad=0.9, arp=0.35, bass=0.0, kick=0.0, hat=0.0, oct=0),
    "lift": dict(pad=1.0, arp=0.55, bass=0.35, kick=0.0, hat=0.0, oct=12),
    "build": dict(pad=0.85, arp=0.5, bass=0.55, kick=0.55, hat=0.18, oct=0),
    "full": dict(pad=1.0, arp=0.6, bass=0.7, kick=0.75, hat=0.25, oct=12),
    "outro": dict(pad=0.9, arp=0.4, bass=0.3, kick=0.0, hat=0.0, oct=0),
}


def hz(m: float) -> float:
    return 440.0 * 2 ** ((m - 69) / 12)


def mood_of(scene_id: str, moods: dict[str, list[str]] | None = None) -> str:
    for mood, ids in (moods or MOODS).items():
        if scene_id in ids and mood in LEVELS:
            return mood
    return "build"


def level_curves(
    scenes: list[tuple[str, float]], n: int, moods: dict[str, list[str]] | None = None
) -> dict[str, np.ndarray]:
    """Per-instrument gain over time, smoothed so moods blend over about a second."""
    keys = ["pad", "arp", "bass", "kick", "hat", "oct"]
    curves = {k: np.zeros(n) for k in keys}
    t0 = 0.0
    for sid, dur in scenes:
        a, b = int(t0 * SR), min(n, int((t0 + dur) * SR))
        for k in keys:
            curves[k][a:b] = LEVELS[mood_of(sid, moods)][k]
        t0 += dur
    win = int(1.2 * SR)
    for k in keys:
        if k != "oct":  # moving average via a running sum (a direct convolution is far too slow here)
            c = np.concatenate([[0.0], np.cumsum(np.pad(curves[k], (win // 2, win - win // 2), mode="edge"))])
            curves[k] = (c[win:] - c[:-win])[:n] / win
    return curves


def chord_at(t: float) -> list[int]:
    return CHORDS[int(t // (2 * BAR)) % len(CHORDS)]


def env_adsr(n: int, a: float, r: float) -> np.ndarray:
    e = np.ones(n)
    na, nr = min(n, int(a * SR)), min(n, int(r * SR))  # a note cut short by the video's end
    if na:
        e[:na] = np.linspace(0, 1, na)
    if nr:
        e[-nr:] *= np.linspace(1, 0, nr)
    return e


def saw(f: float, n: int, phase: float = 0.0) -> np.ndarray:
    t = np.arange(n) / SR
    return 2 * ((t * f + phase) % 1.0) - 1


def pad(total: float) -> np.ndarray:
    n = int(total * SR)
    out = np.zeros((n, 2))
    span = 2 * BAR
    lp = butter(2, 2400, "low", fs=SR, output="sos")
    k = 0
    while k * span < total:
        start = k * span
        dur = span + 1.5  # overlap: each chord rings into the next
        m = int(min(dur, total - start) * SR)
        if m <= 0:
            break
        voice = np.zeros((m, 2))
        for note in CHORDS[k % len(CHORDS)]:
            f = hz(note - 12)
            voice[:, 0] += saw(f * 0.997, m, 0.1) + 0.5 * saw(f * 1.004, m, 0.6)
            voice[:, 1] += saw(f * 1.003, m, 0.3) + 0.5 * saw(f * 0.996, m, 0.8)
        voice = sosfilt(lp, voice, axis=0) * env_adsr(m, 1.4, 1.6)[:, None] * 0.06
        a = int(start * SR)
        out[a : a + m] += voice[: n - a]
        k += 1
    return out


def pluck(f: float, dur: float) -> np.ndarray:
    m = int(dur * SR)
    t = np.arange(m) / SR
    # harmonics fade faster than the fundamental, like a plucked string
    tone = sum(
        a * np.sin(2 * np.pi * f * h * t) * np.exp(-t * (6.0 + 5.0 * h))
        for h, a in [(1, 1.0), (2, 0.55), (3, 0.32), (4, 0.18), (5, 0.1), (6, 0.06)]
    )
    return tone * env_adsr(m, 0.003, 0.02)


def arp(total: float, octave: np.ndarray) -> np.ndarray:
    n = int(total * SR)
    out = np.zeros((n, 2))
    step = BEAT / 2
    pattern = [0, 1, 2, 3, 2, 1, 3, 2]
    i = 0
    while i * step < total:
        t = i * step
        ch = chord_at(t)
        note = ch[pattern[i % len(pattern)]] + 12 + int(octave[min(n - 1, int(t * SR))])
        p = pluck(hz(note), 0.9)
        a = int(t * SR)
        m = min(len(p), n - a)
        pan = 0.5 + 0.3 * (1 if i % 2 else -1)
        out[a : a + m, 0] += p[:m] * (1 - pan) * 0.16
        out[a : a + m, 1] += p[:m] * pan * 0.16
        i += 1
    return out


def bass(total: float) -> np.ndarray:
    n = int(total * SR)
    out = np.zeros(n)
    i = 0
    while i * BEAT < total:
        t = i * BEAT
        f = hz(chord_at(t)[0] - 24)
        m = min(int(BEAT * SR), n - int(t * SR))
        tt = np.arange(m) / SR
        tone = np.tanh(1.6 * np.sin(2 * np.pi * f * tt)) * np.exp(-tt * 2.2) * env_adsr(m, 0.01, 0.05)
        out[int(t * SR) : int(t * SR) + m] += tone * 0.22
        i += 1
    return np.stack([out, out], axis=1)


def kick(total: float) -> np.ndarray:
    n = int(total * SR)
    out = np.zeros(n)
    m = int(0.45 * SR)
    tt = np.arange(m) / SR
    f = 45 + 85 * np.exp(-tt * 28)
    one = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-tt * 9) * 0.55
    i = 0
    while i * BEAT < total:
        a = int(i * BEAT * SR)
        k = min(m, n - a)
        out[a : a + k] += one[:k]
        i += 1
    return np.stack([out, out], axis=1)


def hats(total: float, rng: np.random.Generator) -> np.ndarray:
    n = int(total * SR)
    out = np.zeros((n, 2))
    hp = butter(4, 7000, "high", fs=SR, output="sos")
    m = int(0.06 * SR)
    one = sosfilt(hp, rng.standard_normal(m)) * np.exp(-np.arange(m) / SR * 60) * 0.16
    i = 0
    while i * BEAT < total:
        a = int((i + 0.5) * BEAT * SR)
        k = min(m, n - a)
        if k > 0:
            out[a : a + k, 0] += one[:k] * 0.8
            out[a : a + k, 1] += one[:k]
        i += 1
    return out


def whooshes(scenes: list[tuple[str, float]], total: float, rng: np.random.Generator) -> np.ndarray:
    n = int(total * SR)
    out = np.zeros((n, 2))
    dur = 0.9
    m = int(dur * SR)
    noise = rng.standard_normal((m, 2))
    t0 = 0.0
    for idx, (_, d) in enumerate(scenes):
        if idx > 0:
            # rising band-passed noise centred on the cut
            parts = []
            for c in range(4):
                lo, hi = 300 * 2**c, 600 * 2**c
                sos = butter(2, [lo, hi], "band", fs=SR, output="sos")
                seg = sosfilt(sos, noise, axis=0)
                w = np.zeros(m)
                q = m // 4
                w[c * q : (c + 1) * q] = np.hanning(q)
                parts.append(seg * w[:, None])
            sweep = np.sum(parts, axis=0) * np.hanning(m)[:, None] * 0.05
            a = int((t0 - dur * 0.6) * SR)
            if a >= 0:
                k = min(m, n - a)
                out[a : a + k] += sweep[:k]
        t0 += d
    return out


def reverb(x: np.ndarray, rng: np.random.Generator, seconds: float = 2.4, wet: float = 0.28) -> np.ndarray:
    m = int(seconds * SR)
    t = np.arange(m) / SR
    ir = rng.standard_normal((m, 2)) * np.exp(-t * 3.0)[:, None]
    ir /= np.sqrt(np.sum(ir**2, axis=0))
    lp = butter(1, 5000, "low", fs=SR, output="sos")
    ir = sosfilt(lp, ir, axis=0)
    y = np.stack([fftconvolve(x[:, c], ir[:, c])[: len(x)] for c in range(2)], axis=1)
    return x * (1 - wet) + y * wet * 1.6


def build(
    path: Path,
    scenes: list[tuple[str, float]],
    whooshes_on: bool = True,
    moods: dict[str, list[str]] | None = None,
) -> Path:
    """Render the soundtrack for these (scene id, seconds) and write a 16-bit stereo WAV.

    moods maps a mood (calm, lift, build, full, outro) to scene ids, as in script.yaml → music.moods.
    """
    total = sum(d for _, d in scenes)
    n = int(total * SR)
    rng = np.random.default_rng(2026)
    lv = level_curves(scenes, n, moods)
    tonal = pad(total) * lv["pad"][:, None] + arp(total, lv["oct"]) * lv["arp"][:, None]
    tonal = reverb(tonal, rng)
    mix = (
        tonal
        + bass(total) * lv["bass"][:, None]
        + kick(total) * lv["kick"][:, None]
        + hats(total, rng) * lv["hat"][:, None]
    )
    if whooshes_on:
        mix += whooshes(scenes, total, rng)
    # fade in and a long fade out on the last chord
    fade_in, fade_out = int(1.0 * SR), int(min(5.0, total / 4) * SR)
    mix[:fade_in] *= np.linspace(0, 1, fade_in)[:, None]
    mix[-fade_out:] *= np.linspace(1, 0, fade_out)[:, None] ** 1.5
    mix = np.tanh(mix * 1.4) / np.tanh(1.4)  # gentle saturation, no hard clipping
    mix *= 0.89 / max(1e-9, np.max(np.abs(mix)))
    pcm = (mix * 32767).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


if __name__ == "__main__":
    import yaml

    here = Path(__file__).resolve().parent
    cfg = yaml.safe_load((here / "script.yaml").read_text(encoding="utf-8"))
    fmt = sys.argv[1] if len(sys.argv) > 1 else "youtube"
    out = build(
        here / "out" / f"music-{fmt}.wav",
        [(k, float(v)) for k, v in cfg["formats"][fmt]["scenes"].items()],
        whooshes_on=cfg.get("music", {}).get("whooshes", True),
        moods=cfg.get("music", {}).get("moods"),
    )
    print(f"  {out}")
