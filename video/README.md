# PCNME explainer videos

Animated videos that explain PCNME without maths: the problem, the idea, the system, how it decides, a real
run from the viewer, the results, and links. Four versions, all drawn by code from three text files, so every
word, timing, colour, link and your photo can be changed and the videos rendered again by one command.

| Video | Size | Length | Scenes |
| --- | --- | --- | --- |
| `out/youtube-en/PCNME-youtube-en.mp4` | 1920×1080 | 3:51 | all 18 |
| `out/youtube-ar/PCNME-youtube-ar.mp4` | 1920×1080 | 3:51 | all 18, Arabic |
| `out/mobile-en/PCNME-mobile-en.mp4` | 1080×1920 | 1:31 | 11 (the phone cut) |
| `out/mobile-ar/PCNME-mobile-ar.mp4` | 1080×1920 | 1:31 | 11, Arabic |

Each `out/<video>/` folder also has:

| File | What it is |
| --- | --- |
| `narration.md` | The voiceover script for that video, scene by scene, with the start time of each part |
| `music.m4a` | The soundtrack alone (generated, no samples, free to publish) |
| `captions.srt` | Subtitles of the narration |
| `description.md` | Title, description, links (and chapters for YouTube), ready to paste |
| `thumbnail.jpg` | The title card: 1280×720 for YouTube, 1080×1920 for phones |
| `clips/` | One clip per scene, for reordering in CapCut. Not in git: `render.py` makes them (section 3) |

The videos carry the music but no voice: nothing here can synthesise speech. Section 1 adds the voice.

**Before posting:** the end card shows the links in `script.yaml`. The paper says "link in the description",
and the code link points to the public repository `github.com/imadbenmadi/PCNME`, which does not exist yet.
Post after publication, and check both links first.

---

## 1. Add the voice (CapCut, about 30 minutes per video)

**Make the voice.** Two ways:

- **ElevenLabs** (most natural, English and Arabic). Open *Text to Speech*, pick a calm narrator voice (for
  Arabic, a voice that reads Modern Standard Arabic well), paste one part of `narration.md` at a time and
  download each part. The YouTube scripts are about 2,900 characters (English) and 2,600 (Arabic), the phone scripts about 850 and 750. The free
  plan has a monthly character quota and conditions on attribution and commercial use: read them, or pay for
  a month.
- **CapCut's own voice:** *Text → Add text*, paste a part, then *Text to speech*. Quicker, less natural.

**Put it together in CapCut (desktop):**

1. New project → Import → `PCNME-<video>.mp4` and your voice files.
2. Drag the video onto the timeline. It already has the music.
3. Put each voice part on an audio track at the start time written in `narration.md`, for example
   `## 04. where: starts at 0:26.5`. Every scene is a little longer than its narration, so each part fits.
4. Lower the video's own sound to about −12 dB so the voice stays clear (select the clip → Audio → Volume).
   If you prefer the music alone, under the voice, import `music.m4a` and mute the video's audio.
5. Phone videos: *Captions → Auto captions* adds burnt-in subtitles (most phone viewers watch muted). In the
   phone videos the area below about two thirds of the height is kept clear for them.
6. Export: 1080p, 30 fps (for phone videos CapCut keeps the 9:16 size).

If a voice part runs longer than its scene, lengthen that scene in `script.yaml` and render again
(section 3): only that scene is redrawn, and the music follows the new timing.

**On YouTube:** paste `description.md`, upload `thumbnail.jpg`, and add `captions.srt` under *Subtitles →
Upload file → With timing* (or *Without timing* to let YouTube align the text to your voice).

## 2. What the videos show

| Scene | YouTube | Phone | Shows |
| --- | --- | --- | --- |
| title | 5.5 s | 3.5 s | Your photo, PCNME, your name |
| hook | 9 | 6.5 | A car on the road, camera frames streaming out |
| deadline | 12 | 8.5 | Objects detected in a frame; the ≈100 ms budget runs out; too much work for the car |
| where | 14 | 10 | Fog node: close, fills up. Cloud: powerful, far (the trip is too late) |
| harder | 12.5 | – | Many cars fill the queue; the car changes zone and the result follows it |
| twoways | 16 | 10 | Optimiser (great plans, slow) vs learning agent (fast, learns by failing) |
| idea | 8 | 6 | The optimiser teaches the agent |
| overview | 16.5 | – | The system: city grid, four fog zones (radio, fog server, decision maker), the MQTT broker, one link to the cloud, the three steps |
| offline | 13 | – | Step 1: NSGA-II plans converging to a front; the knee point |
| learn | 12.5 | – | Step 2: the knee plan replayed as lessons; the agent is ready before going live |
| sort | 13 | – | Step 3: the TOF-Broker rule: boulders to the cloud, pebbles to the agent, with the real T1/T2 examples |
| decide | 20 | 12 | Inside the agent: 48 inputs (5 + 36 + 6 + 1), 6 options, masks, the pick, learning from the result |
| follow | 16 | – | GPS every 100 ms, exit-time prediction, the task placed ahead in the next zone, the result published once and delivered by the broker |
| footage | 13 | 9 | The real viewer: PCNME vs Greedy, S3, seed 3000 (YouTube: side by side; phone: stacked) |
| results | 16 | 10 | On time 98.4 / 92.3 / 86.3 %, dropped 1.2 / 6.9 / 12.2 %, energy 2.36 / 2.81 / 3.92 J |
| coldstart | 12.5 | 8 | Training curves: first episode 89.8 % vs 79.3 % from scratch (real data) |
| scope | 11 | – | 2 maps, 8 methods, 6 scenarios, 20 seeds, a Docker testbed |
| end | 11 | 8 | Photo, name, the links |

Where the facts come from: `docs/system-design.md` (sections 3, 7.1, 7.2, 10, 11.1, 13), `docs/RESULTS.md`
(VFC grid, S3, 20 seeds; "best published DRL" is VFC PPO) and `data/vfc/train/S3-*/episodes.csv`. The footage
is one seed: Greedy there ends at 98.0 %, better than its 20-seed average, so the scene only points at the
moment Greedy starts dropping tasks; the averages are in the results scene.

## 3. Change anything yourself

Three files hold everything:

| File | Holds |
| --- | --- |
| `script.yaml` | Which videos to make; each format's scenes and their lengths; the photo; the links; the colours (light and dark); the numbers; the music |
| `lang/en.yaml` | Every English word: narration, phone narration, on-screen text, your name, role, affiliation, supervisor, link labels, YouTube description and chapters |
| `lang/ar.yaml` | The same in Arabic |

**One-time setup** on the desktop, from the repository root:

```
uv run --with playwright playwright install chromium
```

**Render** (first time 40–60 minutes for all four videos; afterwards only what changed is redrawn):

```
uv run --with playwright --with pyyaml --with numpy --with scipy --with imageio-ffmpeg python video/render.py
```

The `--with` packages are for this command only: `pyproject.toml` and `uv.lock` are not touched, and
`imageio-ffmpeg` brings its own ffmpeg. Options go after `render.py`:

| Option | Does |
| --- | --- |
| `--only mobile-ar` | Renders only that video (repeatable): `youtube-en`, `youtube-ar`, `mobile-en`, `mobile-ar` |
| `--still youtube-ar:results:12` | Writes one frame (video, scene, seconds) to `out/stills/` in seconds: check a change before rendering. Works for any scene in any format, even one the format does not use yet |
| `--scene live` | Redraws only that scene (repeatable) |
| `--force` | Redraws everything |
| `--no-music` | No soundtrack |
| `--chrome` | Uses your installed Google Chrome instead of Playwright's Chromium |

**Common changes:**

| To change | Edit |
| --- | --- |
| **Your photo** | Replace `assets/photo.jpg` (any size; JPG, or a PNG with a transparent background). Then set `photo.focus` in `script.yaml` to the point to centre (x and y from 0 to 1, e.g. your face at 50 % across and 35 % down → `{ x: 0.5, y: 0.35 }`) and `photo.zoom` (1 = whole picture, 1.5 = closer). Check with `--still youtube-en:title:4` |
| Add ELTE and your supervisor | `author.affiliation` and `author.supervisor` in `lang/en.yaml` and `lang/ar.yaml` |
| Your name in Arabic letters | `author.name` in `lang/ar.yaml` |
| A sentence on screen | the scene's `text` in `lang/*.yaml` |
| What the voice says | the scene's `narration` / `narration_mobile` (then use the new `narration.md`) |
| A scene's length | its number under `formats` in `script.yaml` (the animation stretches with it) |
| Which scenes a video has, their order | the list under `formats` (every scene works in both sizes) |
| A new video, e.g. English phone cut with all scenes | add a format under `formats`, then a line under `videos` |
| The links | `links` in `script.yaml`; their labels in `lang/*.yaml` |
| Colours, or a dark background | `theme` and `themes` in `script.yaml` |
| The music | `music` in `script.yaml` (`enabled`, `volume_db`, `whooshes`, and which mood each scene gets) |

Arabic text: Latin words and numbers can stay inside Arabic sentences, but a number followed by a Latin unit
("23 ms") shows reversed inside an Arabic sentence, so write units in Arabic there ("23 ميلي ثانية").

## 4. Record the viewer footage again

`assets/viewer.mp4` (and `assets/viewer.json`, the positions of the panes and figures) are recorded frame by
frame from the exported viewer, in light mode:

```
uv run --with playwright --with numpy --with pillow --with imageio-ffmpeg python video/capture_viewer.py --viewer ../pcnme-history-viewer
```

Options: `--run "vfc/S3/pcnme/3000/fast/greedy"` (the viewer address after `#`), `--start 44` and
`--seconds 14` (run time), `--speed 1`, `--theme dark`. The highlights in the footage scene follow
`viewer.json` by themselves; when they appear is set in `script.yaml` → `assets`.

## 5. How it works

| File | Role |
| --- | --- |
| `render.py` | Merges `script.yaml` with a language file for each video, opens `engine/index.html` in a headless browser, draws every frame, encodes one clip per scene with ffmpeg, joins them, adds the music, and writes the narration, captions, description and thumbnail |
| `engine/scenes.js` | One drawing function per scene, each laid out for 16:9 and 9:16 and for right-to-left text |
| `engine/draw.js` | Shared drawing: timing curves, Latin and Arabic text, road, car, tower, server, cloud, packets, network, photo |
| `engine/main.js` | Loads a video's settings and assets; draws a frame on request |
| `engine/fonts/` | Inter and IBM Plex Sans Arabic (SIL Open Font License, see the `LICENSE-*` files) |
| `music.py` | Synthesises the soundtrack: calm while the problem is explained, building through "how it works", fullest on the results, sweeps at scene changes |
| `capture_viewer.py` | Records the viewer footage and its geometry |
| `assets/` | Your photo, the viewer recording |
| `data/training-S3.json` | Training curves for the cold-start scene, built from `data/vfc/train` |

Every frame depends only on the scene and the time, so a render is exact and repeatable.
