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
| `narration.md` | The narration script for that video, scene by scene, with the start time of each part |
| `music.m4a` | The soundtrack alone (generated, no samples, free to publish) |
| `captions.srt` | Subtitles of the narration, timed to the real voice |
| `description.md` | Title, description, links (and chapters for YouTube), ready to paste |
| `thumbnail.jpg` | The title card: 1280×720 for YouTube, 1080×1920 for phones |
| `clips/` | One silent clip per scene. Not in git: `render.py` makes them (section 3) |

The videos carry the spoken narration (ElevenLabs), the music ducked under it, and on the phone formats
burnt-in captions. The voice parts are in `voice/<video>/` (section 1).

**Before posting:** the end card shows the links in `script.yaml`. The paper says "link in the description",
and the code link points to the public repository `github.com/imadbenmadi/PCNME`, which does not exist yet.
Post after publication, and check both links first.

---

## 1. The voice

`render.py --voice` speaks every scene's narration with ElevenLabs text to speech, mixes it with the music and,
on the formats with `captions: true` in `script.yaml` (the phone formats), draws captions into the frames.

| | |
| --- | --- |
| Voices | Ready-made voices from the ElevenLabs Voice Library, added to *My Voices*. English: *Michael Dan - British Documentary Narrator*. Arabic: *Hazem - Calm Arabic Narrator* (Modern Standard Arabic). Their ids, the model and the voice settings are in `script.yaml` → `voice` |
| Model | `eleven_multilingual_v2` (Arabic included) |
| Plan | Library voices need a paid plan through the API (Starter is enough). The four scripts are about 7,000 characters |
| Key | The environment variable `ELEVENLABS_API_KEY` only (Windows: `setx ELEVENLABS_API_KEY "..."`, then a new terminal). Never put it in a file |

**What it does:**

1. Each scene's narration (`narration` on YouTube, `narration_mobile` on phones) becomes one part,
   `voice/<video>/NN-<scene>.mp3`. `voice/<video>/parts.json` keeps the hash of (text, voice, model, settings)
   and the measured length of each part; ElevenLabs is called only for a part whose hash changed. Before
   calling, `render.py` prints the number of characters it is about to send.
2. Each part starts 0.4 s after its scene starts (`voice.lead_in`). If a part is longer than its scene minus
   0.6 s (`voice.tail`), `render.py` lengthens that scene in `script.yaml` by the difference, rounded up to
   0.5 s, prints which, and draws it again.
3. The music is ducked under the voice by a sidechain compressor (about 14 dB under speech, full between
   parts) and the mix is brought to −14 LUFS (`voice.mix`).
4. `captions.srt` is timed to the measured voice: each part's speech is shared between its sentences (long
   sentences split, at most two lines) by their length. The phone videos draw the same captions in the
   engine: white rounded box, dark text, the video's fonts, Arabic right to left, in the lower third
   (`voice.captions`).

Without `--voice` the videos are rendered as before: music only, no captions.

To change what is said, edit the narration in `lang/*.yaml` and render again with `--voice`: only that part
is spoken again and only that scene is redrawn. To try another voice, change its `voice_id` (from *My Voices*
→ ⋮ → *Copy voice ID*) or settings: every part of that language is spoken again.

**On YouTube:** paste `description.md`, upload `thumbnail.jpg`, and add `captions.srt` under *Subtitles →
Upload file → With timing*.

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
| `--voice` | Adds the spoken narration and, on the phone formats, the captions (section 1) |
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
| What the voice says | the scene's `narration` / `narration_mobile`, then render with `--voice` |
| The voice, its speed or the captions | `voice` in `script.yaml` |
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
| `render.py` | Merges `script.yaml` with a language file for each video, opens `engine/index.html` in a headless browser, draws every frame, encodes one clip per scene with ffmpeg, joins them, adds the music (and with `--voice` the narration), and writes the narration, captions, description and thumbnail |
| `engine/scenes.js` | One drawing function per scene, each laid out for 16:9 and 9:16 and for right-to-left text |
| `engine/draw.js` | Shared drawing: timing curves, Latin and Arabic text, road, car, tower, server, cloud, packets, network, photo |
| `engine/main.js` | Loads a video's settings and assets; draws a frame on request |
| `engine/fonts/` | Inter and IBM Plex Sans Arabic (SIL Open Font License, see the `LICENSE-*` files) |
| `voice.py` | The narration: ElevenLabs text to speech, the cache in `voice/`, the scene lengths, the caption timing, the ducked mix |
| `music.py` | Synthesises the soundtrack: calm while the problem is explained, building through "how it works", fullest on the results, sweeps at scene changes |
| `capture_viewer.py` | Records the viewer footage and its geometry |
| `assets/` | Your photo, the viewer recording |
| `data/training-S3.json` | Training curves for the cold-start scene, built from `data/vfc/train` |

Every frame depends only on the scene and the time, so a render is exact and repeatable.
