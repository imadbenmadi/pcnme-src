# PCNME viewer

The viewer replays a finished run as it happened: the cars moving, each task travelling to where it was placed and
coming back on time, late or not at all, the queues filling, the WAN pipe, the agent's decisions. Two runs on the
same seed can play side by side. Everything on screen comes from the run's logs ([METRICS.md](../../../docs/METRICS.md));
nothing is simulated in the page.

**Online:** [imadbenmadi.github.io/pcnme-history-viewer](https://imadbenmadi.github.io/pcnme-history-viewer/)
(seed 3000 of every run, and the testbed runs).

![PCNME and Greedy side by side](../../../docs/img/viewer-compare-s3.png)

On your machine it also shows every seed, the training curves of a `train.py` that is running, and live testbed
runs:

```bash
uv run python view.py            # http://127.0.0.1:8765, opens the browser
uv run python view.py --port 9000 --no-browser
```

It lists the whole design and says what is missing. The picker shows every scenario, method and seed; a choice
without a run is marked "not evaluated" or "not trained", and its pane says why (for example a scenario being
rerun, QUESTIONS Q60). A trace map with traces but no results (LuST before its training) shows a traffic preview:
the real roads, the zones and SUMO's vehicles, with no tasks. A map with neither is listed "in development".

No build step and no new dependency: a standard-library HTTP server and plain ES modules with Canvas 2D.

## Another machine (a laptop): export

```bash
uv run python -m pcnme.viewer.export                  # seed 3000 of every run and the testbed -> ../pcnme-history-viewer (~190 MB)
uv run python -m pcnme.viewer.export --seeds all      # every seed (several GB)
```

The folder holds the page, the replays pre-built and gzipped, and `serve.py` (`standalone.py`: standard library
only). Copy it anywhere and run `python serve.py`; on Windows, double-click `start.bat` to open it and `stop.bat` to stop it
(`start.sh` and `stop.sh` elsewhere). No repository, uv or packages are needed.
Export again after new runs; replays already in the folder are kept.

The same folder is also a static website. Its root `index.html` sets `<meta name="pcnme-data" content="data/">`,
which makes `core/api.js` read the exported files directly and unzip the replays in the browser
(`DecompressionStream`), so it needs no server. That is how it is hosted on GitHub Pages: push the folder to a
repository and turn on Pages (Settings → Pages → Deploy from a branch, `main`, `/ (root)`). Pages allows 1 GB per
site and 100 MB per file, which fits seed 3000 (about 160 MB). Every seed (several GB) needs a bigger static host
such as Cloudflare R2 or Hugging Face; the files are the same. Live runs and training curves need the local
server and are not exported.

## Layout

```
viewer/
  server.py              HTTP: the page (static/) and the JSON API over the source registry
  export.py              writes a portable folder (page + pre-built replays + standalone.py as serve.py)
  standalone.py          the exported folder's server: the same API from files, standard library only
  sources/
    base.py              the interface: SourceInfo, Source, ReplaySource, Placeholder, Registry
    replay.py            ParquetSource: a map's run directories -> runs() and replay(run_id)
    traffic.py           MapSource (runs + a trace map's traffic previews), status() of the design
    __init__.py          default_registry(): VFC and LuST, each with whatever runs and traces exist
  static/
    index.html, css/style.css
    js/main.js           the shell: source switcher, view by kind, clock, panel, keyboard
    js/core/             no DOM views here
      api.js             fetch helpers: the server's API, or the exported files (static mode)
      sources.js         page-side adapters, one per source kind (replay now)
      model.js           the city-model contract every view reads, and ReplayModel
      clock.js           play / pause / speed / seek; views draw "the state at clock.t"
      theme.js           colour tokens from the CSS for the canvases
      format.js          names, number formats, bisection
    js/views/            DOM and canvas; they read a model, never a source
      city.js            CityView: the map, zones, links, WAN, cloud, cars, task packets
      run-pane.js        a header with the statistics strip above a CityView
      panel.js           the details panel (car, task, zone, WAN, cloud)
      controls.js        transport controls
      picker.js          scenario / method / seed / source and the comparison method
      placeholder.js     the "in development" state of a source that is not ready
```

## The data flow

```
source (Python)  ->  /api/...  ->  adapter (core/sources.js)  ->  model (core/model.js)  ->  views
```

A view only calls the model's methods (the contract at the top of `core/model.js`: positions, slots, queues,
the WAN, tasks around a time, running statistics). It does not know whether the model was built from a finished
run or is being fed live.

## Add a source

1. Python: a class with `info: SourceInfo` (a new `kind`, or `replay`) and the methods of its kind in
   `sources/<name>.py`; register it in `sources/__init__.py:default_registry()`.
   A source that is not ready yet is a `Placeholder(SourceInfo(..., status="development", notes={...}))`; the
   page shows its title, summary and steps.
2. API: a replay source needs nothing new. A live kind adds its endpoint in `server.py:api()` (or a streaming
   handler next to it).
3. Page: an adapter class in `core/sources.js`, added to `ADAPTERS` under its kind.

A replay source also answers `status()`: the design's scenarios, methods and seeds, and per scenario x method
"evaluated" (with its seeds), "trained" or "not trained", plus notes per scenario.

The live kinds (built 11 Nov):

- `live-testbed` (`sources/live.py`, PLAN V3): a testbed run started with `run_live.py` pushes live points to
  InfluxDB (`testbed/live.py`). The page polls `/api/live?source=live&run=...&since=<cursor>` once a second; the
  answer holds the tasks closed since the cursor (the replay's columns), the zones' samples (slots and the agent's
  online learning) and the cars' positions. `LiveBuffer` (core/model.js) keeps them and `liveModel()` rebuilds a
  ReplayModel after each poll, so CityView, the panel and the statistics read a live run through the same contract.
  The clock runs in real time 3 s behind the newest data (a task is known once its anchor reports it closed).
- `live-training` (`sources/training.py`, PLAN V4): every training under `data/<map>/train/` (episodes.csv,
  train.log, training.json), "running" while train.py writes to it; `views/training.js` draws the curves and the
  log and polls a running one every 5 s.

Both are polled rather than streamed: simple, standard library only, and either side can restart.

## Add a view

A view is a class in `js/views/` that takes a container and a model and draws `(t, selection)`. Read the model's
methods only; use `core/theme.js` colours and `core/format.js` formats. Wire it in `main.js` (or inside a pane like
`run-pane.js`). If it needs data the model does not offer, add a method to the contract in `core/model.js` and to
every model that implements it, and the field to `sources/replay.py`.

## Design rules

One accent colour (`--accent`); green, amber and red only for task outcomes. Every motion shows data: cars move
with their logged positions, packets travel during their logged upload, forward and result times, coverage fill
follows the zone's load, queue bars and the WAN pipe follow their logged values. Light and dark themes follow the
system.

Keys: Space play/pause, arrow keys step 1 s (Shift: 5 s), `[` `]` speed, H hide the bar, F full screen, Esc
close the panel. The URL keeps the selection (`#vfc/S3/pcnme/3000/fast/greedy`), so a view can be shared as a link.
