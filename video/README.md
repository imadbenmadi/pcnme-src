# PCNME explainer video

A 3-minute animated video for YouTube and social media: the problem, the idea, how PCNME works (no
maths), a real run from the viewer, the results, and links. Every frame is drawn by code from
`script.yaml`, so texts, timings, colours and links can be changed and the video rendered again
without editing anything by hand.

**Ready to use now:**

| File | What it is |
| --- | --- |
| `out/PCNME.mp4` | The full video, 1920×1080, 30 fps, 3:00, with the generated soundtrack and no voice |
| `out/clips/01-title.mp4` … `15-end.mp4` | The same video as one silent clip per scene, for CapCut |
| `out/music.m4a` | The soundtrack alone, timed to the clips |
| `out/narration.md` | The voiceover script, scene by scene, with the start time of each part |
| `out/captions.srt` | Subtitles of the narration, for YouTube |
| `out/youtube.md` | Title, description, chapters and an upload checklist |
| `out/thumbnail.jpg` | The title card at 1280×720, for the YouTube thumbnail |

Before posting: the end card shows the links in `script.yaml`. The paper link says "link in the
description" and the code link points to the future public repository `github.com/imadbenmadi/PCNME`.
Post only after the paper is out (the code and the paper stay private until then), and check both links.

---

## 1. Make the final video with a voice (CapCut, about 30 minutes)

The video has no voice: nothing here can synthesise speech. Two ways to get one:

- **ElevenLabs** (most natural). Sign in, open *Text to Speech*, pick a calm narrator voice, and paste the
  parts of `out/narration.md` one at a time. Download each part as MP3. The whole script is about 2,100
  characters, which fits the free monthly quota. The free plan has conditions on use and attribution:
  read them before publishing, or use a paid plan.
- **CapCut's own voice**: *Text → Add text*, paste a part, then *Text to speech* and pick a voice. Quicker,
  less natural.

Then in CapCut (desktop):

1. **New project → Import**, select all 15 files in `out/clips/` and `out/music.m4a`.
2. Select the 15 clips (they are numbered, so they sort in order) and drag them onto the timeline together.
3. Drag `music.m4a` under them, starting at 0:00. Set its volume to about −12 dB so the voice stays clear.
4. Drag each voice part onto a second audio track at the start time printed in `narration.md`
   (for example `## 04. where — starts at 0:26.5`). Each scene is a little longer than its narration, so
   every part fits inside its scene.
5. Optional: *Captions → Auto captions* for burnt-in subtitles (most social media is watched without sound).
6. **Export**: 1080p, 30 fps.

If one voice part turns out longer than its scene, make the scene longer in `script.yaml` (`duration`)
and render again (section 3): only that scene is redrawn and the music follows the new timing.

For YouTube, `out/youtube.md` has the description with chapters; upload `out/captions.srt` as subtitles
and `out/thumbnail.jpg` as the thumbnail.

## 2. What the video shows

| # | Scene | Length | Shows |
| --- | --- | --- | --- |
| 1 | title | 5.5 s | Photo, PCNME, name |
| 2 | hook | 9 s | A car on the road, camera frames streaming out |
| 3 | deadline | 12 s | Objects detected in a frame; the ≈100 ms budget runs out; too much work for the car |
| 4 | where | 14 s | Fog node: close but few slots (fills up). Cloud: powerful but far (the trip is too late) |
| 5 | harder | 12.5 s | Many cars, the queue grows; a car changes zone and the result follows it |
| 6 | twoways | 16 s | Optimiser (great plans, slow) vs learning agent (fast, learns by failing) |
| 7 | idea | 8 s | The optimiser teaches the agent |
| 8 | offline | 13 s | NSGA-II plans converging to a front; the knee point |
| 9 | learn | 11 s | Demonstrations flow into the network; ready before going live |
| 10 | live | 17.5 s | The heavy-task rule, masked options, the agent's pick, keeps learning |
| 11 | footage | 13 s | The real viewer: PCNME vs Greedy, S3, seed 3000, run time 44–57 s |
| 12 | results | 15 s | On time 98.4 / 92.3 / 86.3 %, energy 2.36 / 2.81 / 3.92 J (S3, VFC grid, 20 seeds) |
| 13 | coldstart | 12.5 s | Training curves: first episode 89.8 % vs 79.3 % from scratch (real data) |
| 14 | scope | 9.5 s | 2 maps, 8 methods, 6 scenarios, 20 seeds, Docker testbed |
| 15 | end | 11 s | Photo, name, the links |

The numbers come from `docs/RESULTS.md` (S3 table) and `data/vfc/train/S3-*/episodes.csv`. The footage
is one seed: there Greedy ends at 98.0 %, better than its 20-seed average of 92.3 %, so the scene only
points at the moment Greedy starts dropping tasks, and the averages are in the results scene.

## 3. Change the video yourself

Everything is in **`script.yaml`**: the narration and on-screen text of every scene, the durations, the
name, role, affiliation and supervisor lines, the photo, the links, the colours, the result numbers and
the music settings. The comments in the file say what each part does.

One-time setup on the desktop (from the repository root):

```
uv run --with playwright playwright install chromium
```

Render (about 10–15 minutes the first time; afterwards only the scenes you changed are redrawn):

```
uv run --with playwright --with pyyaml --with numpy --with scipy --with imageio-ffmpeg python video/render.py
```

The `--with` packages are used for this command only: `pyproject.toml` and `uv.lock` are not touched.
`imageio-ffmpeg` brings its own ffmpeg, so nothing else has to be installed.

Useful options (add them after `render.py`):

| Option | Does |
| --- | --- |
| `--still results:12` | Writes one frame (scene `results`, 12 s in) to `out/stills/` to check a change in seconds |
| `--scene live` | Redraws only that scene (repeat for more), then joins the video again |
| `--force` | Redraws every scene |
| `--no-music` | No soundtrack in `out/PCNME.mp4` |
| `--chrome` | Uses the installed Google Chrome instead of Playwright's Chromium |

Common changes:

| To change | Edit in `script.yaml` |
| --- | --- |
| Add ELTE and the supervisor | `author.affiliation`, `author.supervisor` (shown on the title and end cards) |
| The links on the end card | `links` |
| A sentence on screen | the scene's `text` |
| What the voice says | the scene's `narration` (then use the new `out/narration.md`) |
| A scene's length | its `duration` (the animation stretches with it) |
| Remove or reorder scenes | the `scenes` list |
| The photo | replace `assets/photo.jpg` (square, at least 800 px) or point `author.photo` to another file |
| Colours | `theme` |
| No music, or softer | `music.enabled`, `music.volume_db` |

The drawings themselves (what moves where) are code in `engine/scenes.js`, one function per scene.

## 4. Record the viewer footage again

The footage scene uses `assets/viewer-s3.mp4`, recorded frame by frame from the exported viewer (the
`pcnme-history-viewer` repository) in dark mode:

```
uv run --with playwright python video/capture_viewer.py --viewer ../pcnme-history-viewer
```

Options: `--run "vfc/S3/pcnme/3000/fast/greedy"` (the viewer address after `#`), `--start 44` and
`--seconds 13` (run time), `--speed 1` (seconds of the run per second of video). If the recording changes,
check the `callouts` boxes of the footage scene in `script.yaml`: they are positions in the recording.

## 5. How it works

| File | Role |
| --- | --- |
| `script.yaml` | Everything that can change |
| `render.py` | Opens `engine/index.html` in a headless browser, draws every frame, encodes one clip per scene with ffmpeg, joins them, adds the music, writes the narration, captions, YouTube text and thumbnail |
| `engine/draw.js` | Shared drawing: timing curves, text, road, car, tower, server, cloud, packets, network |
| `engine/scenes.js` | One drawing function per scene |
| `engine/main.js` | Loads the script and the assets; draws a frame on request |
| `engine/fonts/` | Inter (SIL Open Font License, `LICENSE-Inter.txt`), so the text looks the same on every machine |
| `music.py` | Synthesises the soundtrack (no samples): calm while the problem is explained, building through "how it works", fullest on the results, sweeps at scene changes |
| `capture_viewer.py` | Records the viewer footage |
| `assets/` | The photo and the viewer recording |
| `data/training-S3.json` | Training curves for the cold-start scene, built from `data/vfc/train` |
| `out/` | Everything rendered (section 1) |

Every frame depends only on the scene and the time, so a render is exact and repeatable.
