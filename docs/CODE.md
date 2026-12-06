# A tour of the code

This page is for someone opening the code for the first time: a student, a reviewer, or me in a year. It follows
one task from the camera that takes the frame to the line in the results table, and names the file that does
each step. Read it with the code open beside it.

Two habits make the code easier to read:

- **Comments cite the design.** `# system-design 8.4 step 2` or `(6A.3)` points to a section of
  [`system-design.md`](system-design.md), the specification. If the code and a comment seem to disagree, the
  design section says which one is right.
- **Every number is in the config.** [`config/default.yaml`](../config/default.yaml) holds every constant
  with its source (a paper, a measurement or a reason). Internally, everything is in seconds, bits, watts,
  joules and metres.

## One task, start to finish

**1. A car takes a frame.** [`car/car.py`](../src/pcnme/car/car.py) makes tasks at the rate of its scenario:
object detection (T1), segmentation (T2), lane detection (T3) or plate reading (T4). Each task has a size, a
deadline and an id built in [`ids.py`](../src/pcnme/ids.py) (no random UUIDs, so a seed always gives the same
ids). The car's position comes from [`mobility/`](../src/pcnme/mobility): a road grid
([`grid.py`](../src/pcnme/mobility/grid.py)) or real SUMO traces of Luxembourg
([`lust.py`](../src/pcnme/mobility/lust.py), [`traces.py`](../src/pcnme/mobility/traces.py)).

**2. It uploads the frame.** The radio link is shared by every car in the zone and follows Shannon's formula
([`net/radio.py`](../src/pcnme/net/radio.py)). Every link is a first-in, first-out pipe
([`net/pipe.py`](../src/pcnme/net/pipe.py)), so a big upload delays the ones behind it, as on a real link.
Uploads to the cloud cross the backhaul and the WAN in series ([`net/series.py`](../src/pcnme/net/series.py)).

**3. The zone receives it.** [`zone/intake.py`](../src/pcnme/zone/intake.py) takes the task in and
[`zone/zone.py`](../src/pcnme/zone/zone.py) runs everything a fog zone does.

**4. The fixed rule goes first.** The TOF-Broker ([`zone/tof.py`](../src/pcnme/zone/tof.py)) sends a task that is
too heavy for any fog node (its run time on the strongest one is a large share of its deadline) straight to the
cloud. No learning is involved: it is a rule from the task's type and deadline.

**5. Impossible options are removed.** [`zone/masks.py`](../src/pcnme/zone/masks.py) masks the options that
cannot work: no neighbour in that direction, a neighbour that is offline or has not reported for too long, a
node that cannot run this task type, a queue that is full, or an option that cannot meet the deadline even with
no bad luck. The wait estimates behind them are in [`zone/estimates.py`](../src/pcnme/zone/estimates.py).

**6. The agent chooses.** The zone builds the agent's 48 inputs ([`agent/inputs.py`](../src/pcnme/agent/inputs.py)):
for each option, its queue, run time, energy and how soon the car will leave. The network
([`agent/network.py`](../src/pcnme/agent/network.py), a dueling double DQN) scores the six options (here, four
neighbours, the cloud) and [`zone/decision.py`](../src/pcnme/zone/decision.py) applies the choice.

**7. The task runs.** On a fog node, [`node/executor.py`](../src/pcnme/node/executor.py) gives it a GPU or CPU
slot; the run times come from measurements of real YOLO models
([`node/timetable.py`](../src/pcnme/node/timetable.py), [`data/calibration/`](../data/calibration)).

**8. The result goes back.** It is sent to the zone the car is in *now*, which may not be the zone that took the
task; the car ([`car/`](../src/pcnme/car)) drops duplicates. The task closes on time, late, or dropped.

**9. The agent learns from it.** [`agent/reward.py`](../src/pcnme/agent/reward.py) turns the outcome into a reward
that weighs time against energy with w\*. The transition goes to the replay buffer
([`agent/replay.py`](../src/pcnme/agent/replay.py)) and [`agent/online.py`](../src/pcnme/agent/online.py) updates
the network while the city keeps running.

**10. It is logged.** [`metrics/runlog.py`](../src/pcnme/metrics/runlog.py) writes one row per task (and per zone,
link and decision) to Parquet. Every number in the paper is computed from these files
([`metrics/report.py`](../src/pcnme/metrics/report.py), [`metrics/stats.py`](../src/pcnme/metrics/stats.py)).
The column meanings are in [`METRICS.md`](METRICS.md).

[`tests/zone/test_delivery.py`](../tests/zone/test_delivery.py) does steps 3 to 8 by hand, with every delay
fixed, so each number in it can be checked on paper. It is the best place to see the whole path at once.

## Where the agent's knowledge comes from

Before the agent goes live, it is taught by an optimiser:

1. [`expert/window.py`](../src/pcnme/expert/window.py) records a 2-second window of city traffic.
2. [`expert/nsga.py`](../src/pcnme/expert/nsga.py) searches plans for that window with NSGA-II (40 plans,
   20 generations), scoring each by time and energy.
3. [`expert/knee.py`](../src/pcnme/expert/knee.py) finds the knee of the front and its weight w; the median over
   all windows is w\*.
4. [`expert/demos.py`](../src/pcnme/expert/demos.py) replays every plan on the front and records the decisions.
5. [`agent/dqfd.py`](../src/pcnme/agent/dqfd.py) pretrains the network on them (Deep Q-learning from
   Demonstrations).

The NSGA-II pages in [`visual/nsga/`](../visual) show this step by step.

## Two ways to run the same code

- **Fast mode** ([`sim/`](../src/pcnme/sim), [`bus/`](../src/pcnme/bus)): a discrete-event clock and an
  in-process message bus. Every random draw comes from its own seeded stream
  ([`sim/rng.py`](../src/pcnme/sim/rng.py)), so the same seed gives a bit-identical run on any machine. All
  results come from this mode.
- **The testbed** ([`testbed/`](../src/pcnme/testbed), [`docker/`](../docker)): the same zone, car and cloud
  code in Docker containers, talking over real MQTT and HTTP on links shaped with `tc netem`. It measures how far
  the simulation is from a running system.

## The rest

| Folder | What it does |
| --- | --- |
| [`methods/`](../src/pcnme/methods) | the seven methods PCNME is compared with: Greedy, Random, VFC PPO, Tang & Wong (LSTM), QECO, and two D3QN variants |
| [`experiments/`](../src/pcnme/experiments) | builds a city from the config and runs one scenario; the `pcnme` command |
| [`pipeline/`](../src/pcnme/pipeline) | what `train.py`, `evaluate.py` and `run_testbed.py` do: stages, resume, the progress screen |
| [`viewer/`](../src/pcnme/viewer/README.md) | the replay viewer |
| [`fl/`](../src/pcnme/fl) | federated learning between zones (phase 2, not in the results) |
| [`tools/`](../tools) | calibration, the config arithmetic, the testbed comparison, the results document |

The tests in [`tests/`](../tests) mirror this layout, one test file per module.

## The scripts

| Run | It does |
| --- | --- |
| `train.py` | NSGA-II, demonstrations, pretraining and online training for one map |
| `evaluate.py` | the evaluation runs, tables and figures |
| `run_testbed.py` | the same methods on the Docker testbed |
| `start.py` (`start.bat`) | the viewer; `--live` adds a live testbed run |
| `stop_all.py` (`stop.bat`) | stops everything above |

Every command, with how long it takes: [`RUN_TRAINING.md`](../RUN_TRAINING.md).
