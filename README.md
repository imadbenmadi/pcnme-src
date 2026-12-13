# PCNME

[![Dataset DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24500522.svg)](https://doi.org/10.5281/zenodo.24500522)
[![Kaggle](https://img.shields.io/badge/Kaggle-dataset-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/imedbenmadi/pcnme-dataset)
[![Website](https://img.shields.io/badge/Website-PCNME-2563eb)](https://imadbenmadi.github.io/pcnme-history-viewer/)

**Website: [imadbenmadi.github.io/pcnme-history-viewer](https://imadbenmadi.github.io/pcnme-history-viewer/)**. The story,
the results, the replays of every run, the animated explanations and the paper, in the browser.

**Predictive Cloud-Native Mobile Edge.** Where should a moving car's computing task run: on the fog node beside the
road, on a neighbouring one, or in the cloud? PCNME decides this for every task as it arrives, with a reinforcement-learning agent that is first trained on an optimiser's plans.

This is the code, data and paper of my MSc thesis at Eötvös Loránd University (ELTE), Faculty of Informatics,
supervised by Ali Abosinnee. — Imed-eddin Benmadi

## Video

A five-minute explainer: the problem, the idea, the system, how the agent decides, a real run, the results.

<p align="center">
  <a href="video/out/youtube-en/PCNME-youtube-en.mp4">
    <img src="video/out/youtube-en/thumbnail.jpg" alt="PCNME explainer video (4:52), click to play" width="720">
  </a>
  <br>
  <a href="video/out/youtube-en/PCNME-youtube-en.mp4"><b>Watch the video (4:52, English)</b></a>
  ·
  <a href="video/out/mobile-en/PCNME-mobile-en.mp4">phone version (1:39)</a>
</p>

---

## The problem

A connected car produces a steady stream of work: object detection on every camera frame, lane segmentation, plate
reading. The car cannot run all of it, so it sends the tasks away. The time budget is tight:

- a compressed 720p frame is about **76 kB**, and detecting objects in it is useful for about **100 ms**;
- one run of a small YOLOv8 detector takes **22.6 ms** on a roadside GPU, but the cloud is **50–200 ms** away for one round trip;
- a roadside fog node has only a few slots, and when many cars send frames at once, its queue grows;
- and the car keeps moving: a task placed in the zone it is about to leave may finish after it has gone.

Two kinds of methods exist. Optimisers such as NSGA-II find very good placements, but they need minutes and must
know the coming tasks. Reinforcement-learning agents decide in microseconds, but they start from random weights and make bad
decisions for thousands of tasks before they learn. In a real city, many of those are missed deadlines.

## The idea

Let the optimiser teach the agent before it goes live.

![Overview of PCNME](docs/img/overview.png)

1. **Offline**, in a simulator, NSGA-II plans short windows of city traffic against two costs: time and energy.
   Every plan on each Pareto front is replayed and recorded as a demonstration.
2. The **knee** of each front, the point of best balance, gives the weight between time and energy that the agent
   will use in its reward. The optimiser and the agent therefore aim at the same trade-off.
3. A **D3QN** agent is pretrained on the demonstrations with Deep Q-learning from Demonstrations (DQfD), then deployed
   in every fog zone, where it keeps learning from the tasks it closes.
4. In each zone, a fixed rule (the **TOF-Broker**) first sends tasks that no fog node could finish in time straight to
   the cloud, and **masks** remove options that cannot work. The agent chooses among the rest, using 48 inputs that
   include each option's queue, its energy and how soon the car will leave the zone.

## What it achieves

Eight methods, six scenarios, 20 seeds each, on two maps: a city grid and a real traffic crop of central Luxembourg
(LuST). Every method uses the same inputs, actions and training budget.

| Under overload on the grid (S3) | On time | Energy per task |
| --- | --- | --- |
| **PCNME** | **98.4 %** | **2.36 J** |
| Greedy (earliest finish, knows the run times) | 92.3 % | 2.81 J |
| Best published DRL agent (VFC PPO) | 86.3 % | 3.92 J |

**A much smaller cold start.** In its first training episode, PCNME delivers 89.8 % of tasks on time. The same
network trained from scratch starts at 79.3 % and reaches only 87.2 % after one million decisions.

![Tasks on time and energy per task, both maps](docs/img/results.png)

**Where it does not win.** On the real Luxembourg traffic at the morning peak, PCNME (49.4 %) trails
the same network pretrained on the greedy rule (53.7 %). When half the fog nodes have no GPU, the greedy rule is best
(96.9 % against 92.1 %). On the Docker testbed every method loses ground against the simulation, and PCNME ranks
second of eight only under overload and with mixed hardware. All of it is in the paper and in
[`docs/RESULTS.md`](docs/RESULTS.md).

![Training curves](docs/img/training.png)

## See it

**Open the viewer: [imadbenmadi.github.io/pcnme-history-viewer/viewer](https://imadbenmadi.github.io/pcnme-history-viewer/viewer/#vfc/S3/pcnme/3000/fast/greedy)**.
Nothing to install. It replays real runs, car by car and task by task, from their logs: every scenario and method
on both maps (seed 3000), and recordings of the Docker testbed runs. Nothing on screen is computed in the page.
Running the testbed itself needs the code and Docker (below).

![PCNME and Greedy side by side under overload (S3), same seed](docs/img/viewer-compare-s3.png)

Each dot is a car; the circles are the fog zones' radio coverage; a coloured line is a task travelling to where it
was placed, green if it will be on time, amber if late, red if dropped. Click a zone to see what its agent decided:

![The details panel of zone z1: the agent's decisions and rewards](docs/img/viewer-zone-panel.png)

| Real Luxembourg traffic (LuST, morning peak) | A recorded Docker testbed run, PCNME against Greedy |
| --- | --- |
| ![LuST](docs/img/viewer-lust-s3.png) | ![Testbed](docs/img/viewer-testbed-s2.png) |

Keys: Space play or pause, arrows step, `[` `]` speed, F full screen. The address keeps the selection, so a view
can be shared as a link.

On your own machine you also get every seed, the training curves and live testbed runs:

| What | How |
| --- | --- |
| **The viewer**, with all your local runs | double-click `start.bat` (Windows) or `uv run python start.py`, then http://127.0.0.1:8765 |
| **A live testbed run** (Docker) | `start.bat --live` or `uv run python start.py --live` |
| **Animated explainers** of every model: latency, energy, the fog queue, the city, NSGA-II | the pages in [`visual/`](visual/README.md); download one and open it in a browser |
| **The paper** | [`paper/v1/main.pdf`](paper/v1/main.pdf) |

Stop everything with `stop.bat` or `uv run python stop_all.py`. Setup needs [uv](https://docs.astral.sh/uv/) and
nothing else:

```bash
uv sync --locked --all-extras
```

## How it is built

![Architecture](docs/img/architecture.png)

One Python code base runs in two ways. **Fast mode** is a deterministic discrete-event simulator: the same seed gives
a bit-identical run on Windows and Linux, which is what makes 1 920 evaluation runs and the NSGA-II search possible.
The **testbed** runs the very same zone, car and cloud code in Docker containers, with real MQTT (EMQX) and HTTP over
links shaped with `tc netem`, to measure how far the simulation is from a running system.

| Folder | What is in it |
| --- | --- |
| [`src/pcnme/`](src/pcnme) | the system: links, queues, zones, cars, mobility, the agent, NSGA-II, the viewer, the testbed |
| [`config/default.yaml`](config/default.yaml) | every number, each with its source (paper, measurement or reason) |
| [`docs/system-design.md`](docs/system-design.md) | the full design; the code cites its sections |
| [`data/`](data/DATA.md) | calibration, NSGA-II fronts, training logs and results per map |
| [`paper/`](paper/README.md) | the LaTeX paper; its plots are generated from the result files |
| [`visual/`](visual/README.md) | the animated explainers |

New to the code? [`docs/CODE.md`](docs/CODE.md) follows one task through it, file by file.

## Reproduce

[`RUN_TRAINING.md`](RUN_TRAINING.md) has every command. In short: `train.py` runs NSGA-II, the demonstrations,
pretraining and training for a map; `evaluate.py` runs the 960 evaluation runs and writes the tables and figures;
`run_testbed.py` runs the Docker testbed. Each has a `--smoke` option that finishes in a few minutes. On one desktop
(i7-6850K, GTX 1070), training took about 36 hours and evaluation about 5.5 hours for the grid map.

```bash
uv run pytest -q -n auto          # tests
uv run ruff check src tests tools # lint
uv run mypy                       # types
```

## Data, licence and citation

- **Dataset** (per-task logs of every run, NSGA-II fronts, demonstrations, trained agents, LuST traces):
  [doi:10.5281/zenodo.24500522](https://doi.org/10.5281/zenodo.24500522), CC BY 4.0, mirrored on
  [Kaggle](https://www.kaggle.com/datasets/imedbenmadi/pcnme-dataset). What each file holds:
  [`docs/DATASHEET.md`](docs/DATASHEET.md).
- **Code**: MIT ([`LICENSE`](LICENSE)); the archived code release follows the publication of the paper.
- To cite, use [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).

Questions, ideas or a bug: open an issue. I read them.
