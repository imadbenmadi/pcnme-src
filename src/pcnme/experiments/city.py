"""The city in fast mode: zones, the cloud, the bus, the WAN and cars that move (system-design 3, 9.7, 10,
16.2; PLAN M3.8).

Every GPS period (100 ms) each car, in a fixed order: moves on the grid, chooses its access point (in range,
the current one kept unless another is handover_hysteresis_m closer, C13), and sends its GPS to the serving
zone. A car in no zone's coverage is in a gap (C12): it talks to nobody. A task the car creates goes to its
serving zone at the rate of its current distance; if the car changes zone or enters a gap before the
upload's last bit, the upload is cut (9.7): the car keeps the frame and uploads it to the zone it reaches
next with the same task id and its new T^bud_car. It gives the frame up when the budget is gone (9.7.3): hard,
below the fastest possible upload + run + return; soft, past D + L_max (a car-side drop, logged).

The hotspot (18, QUESTIONS Q30): a share h_hot of the cars stays on the roads between z1's intersections, the
rest roam the whole grid; h_hot comes from the map calibration run (experiments/calibrate.py), so that z1
holds hotspot_share of the covered load (1.6 x the mean).
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pcnme.agent.inputs import INPUT_NAMES
from pcnme.bus.bus import Bus
from pcnme.car.car import Car, Task
from pcnme.config import Config
from pcnme.energy import EnergyModel
from pcnme.fl.fedavg import FedClient, FedServer, FedState
from pcnme.ids import TaskId
from pcnme.methods.simple import Greedy, Random
from pcnme.metrics.runlog import RunLog
from pcnme.mobility.grid import RoadGrid, Walker
from pcnme.net.pipe import FifoPipe
from pcnme.net.radio import MIN_DISTANCE, shannon_rate
from pcnme.node.timetable import RunTimeTable, lognormal
from pcnme.sim.clock import EventClock
from pcnme.sim.rng import RandomStreams
from pcnme.zone.decision import OPTIONS
from pcnme.zone.estimates import PathEstimates
from pcnme.zone.layout import POSITIONS, Site
from pcnme.zone.statestore import StateStore
from pcnme.zone.zone import Cloud, Placement, TaskRecord, Zone

DRAIN = 30.0  # s after the last arrival, so every task can close


class Mover(Protocol):
    def position(self, t: float | None = None) -> tuple[float, float]: ...
    def velocity(self, t: float | None = None) -> tuple[float, float]: ...


def choose_zone(
    pos: tuple[float, float],
    serving: str | None,
    centres: Mapping[str, tuple[float, float]],
    radius: float,
    hysteresis: float,
) -> str | None:
    """The access point the car uses now (C13, 18): the nearest in range; the current one is kept unless
    another is at least `hysteresis` closer. None: a coverage gap (C12)."""
    dist = {z: math.dist(pos, c) for z, c in centres.items()}
    in_range = sorted((d, z) for z, d in dist.items() if d <= radius)
    if not in_range:
        return None
    best_d, best = in_range[0]
    if (
        serving is not None
        and dist[serving] <= radius
        and best != serving
        and best_d + hysteresis > dist[serving]
    ):
        return serving
    if serving is not None and dist[serving] <= radius and best == serving:
        return serving
    return best


@dataclass
class CarApp:
    """One car app (15.4): the car, how it moves, its serving zone, and the frames it holds (9.7)."""

    car: Car
    mover: Mover
    hotspot: bool
    serving: str | None = None
    held: dict[TaskId, Task] = field(default_factory=dict)
    uncovered: set[TaskId] = field(default_factory=set)  # held frames made in a gap (Q29)
    uploading: dict[TaskId, str] = field(default_factory=dict)  # task id -> the zone receiving its upload


@dataclass(frozen=True, slots=True)
class CarDrop:
    """A frame the car gave up before any zone held it (9.7.3): "uncovered" if it was made in a coverage gap
    (Q29: reported apart from method drops), else "gave_up" (a cut upload whose budget ran out)."""

    task: Task
    at: float
    kind: str = "gave_up"


def _alive(zone: Zone) -> Callable[[], bool]:
    return lambda: zone.mqtt.alive


def trace_movers(
    cfg: Config, scenario: str, clock: EventClock, fleet: int, streams: RandomStreams
) -> Callable[[str, bool], Mover]:
    """A trace map's fleet for one episode: the scenario's time of day, a slice at a seed-drawn offset."""
    from pcnme.mobility.traces import episode_movers, trace_file
    from pcnme.paths import MapPaths

    path = trace_file(MapPaths(cfg.map.name).traces, cfg.map.scenario_time[scenario])
    if not path.exists():
        raise FileNotFoundError(f"{path}: no traces yet (python train.py --maps {cfg.map.name} makes them)")
    span = cfg.fast_mode.episode_length + DRAIN
    movers = episode_movers(clock, path, fleet, span, streams.generator("mobility", "trace-offset"))
    return lambda car_id, hot: movers[int(car_id[1:])]


def record_rows(log: RunLog, cfg: Config, records: Iterable[TaskRecord]) -> None:
    """The tasks and attempts rows of closed records (METRICS.md): fast mode and the testbed (each zone its
    own anchored records) write the same rows."""
    em = EnergyModel(cfg)
    for r in records:
        p = r.parts
        log.add(
            "tasks",
            r.task.created,
            anchor=r.anchor,
            task_id=str(r.task.task_id),
            type=r.task.task_type,
            cls=r.task.cls,
            outcome=r.outcome,
            boulder=r.route == "cloud",
            latency_s=r.confirm.latency if r.confirm else None,
            deadline_s=r.task.deadline,
            attempts=len(r.attempts),
            energy_j=em.of_record(r).total + em.earlier(r),
            energy_wasted_j=em.earlier(r),
            upload_s=p.get("upload"),
            forward_s=p.get("input"),
            wait_s=p.get("queue"),
            run_s=p.get("run"),
            return_s=p.get("return"),
            zone_changed=int(r.delivered_by is not None and r.delivered_by != r.anchor),
            reward=r.drop_reward,  # a drop before any attempt (7.3): logged, no transition
        )
        for a, i in sorted(r.attempts.items()):
            last = a == max(r.attempts)
            if a == r.result_attempt:
                result = "delivered"
            elif not last:
                e = next((x for x in r.earlier if x.attempt == a), None)
                result = (
                    f"refused_{e.reply}" if e and e.reply in ("full", "late") else (e.reply if e else "lost")
                )
            else:
                result = r.reply if r.reply in ("lost", "no_reply") else (r.outcome or "")
            rep_ = r.report if r.report is not None and r.report.key.attempt == a else None
            rw = r.rewards.get(a)  # 11.4, final at close + G
            log.add(
                "attempts",
                i.t_send,
                anchor=r.anchor,
                executor=i.executor,
                slot_type=rep_.slot if rep_ else "",
                result=result,
                option=i.option,
                attempt=a,
                task_id=str(r.task.task_id),
                t_send_s=i.t_send,
                t_at_executor_s=i.t_at_executor,
                t_start_s=rep_.start if rep_ else None,
                t_finish_s=rep_.finish if rep_ else None,
                t_result_at_car_s=r.result_at_car if a == r.result_attempt else None,
                reward=rw.reward if rw else None,
                reward_kind=rw.kind if rw else "",
                energy_j=rw.energy if rw else None,
                t_waste_s=rw.t_waste if rw else None,
                decided=i.decided,
            )


class City:
    def __init__(
        self,
        cfg: Config,
        scenario: str,
        method: str | Callable[[Config, RandomStreams, str], Placement],
        seed: int,
        n_cars: int | None = None,
        shape: Callable[..., Any] = lognormal,
        mover: Callable[[str, bool], Mover] | None = None,
        *,
        usage: str = "training",
        logging: bool = True,
        shuffle_neighbours: bool = False,
        method_name: str | None = None,
        fed: FedState | None = None,
    ) -> None:
        """`usage`: the seed range (fast_mode.seed_split): training, or nsga2_and_demos for NSGA-II windows
        and demonstrations (16.3: never evaluation seeds). `logging`: the per-period rows (positions, zones,
        pipes); off for NSGA-II evaluations, which read only the task records. Neither changes the run.
        `shuffle_neighbours`: training (13.6): each zone's neighbour positions are permuted for this episode,
        drawn from its neighbour_order stream. A placement with an `attach(zone)` method is attached to its
        zone (the online learner, M6.5). `fed`: the FedAvg state that outlives this episode (13.7; with
        ablation.federated other than none every zone's learner joins the rounds). `method_name`: the
        method tag of the logs (METRICS.md) when `method` is a factory."""
        self.cfg = cfg
        self._logging = logging
        self.scenario = cfg.scenarios[scenario]
        self.log = RunLog(scenario, method_name or (method if isinstance(method, str) else "custom"), seed)
        self.clock = clock = EventClock()
        self.streams = streams = RandomStreams.from_config(cfg, seed, usage)
        self.bus = bus = Bus(clock, streams, cfg.links.broker_extra_delay)
        table = RunTimeTable.from_config(cfg, shape)
        self.wan = FifoPipe(cfg.derived.b_wan)
        self.cloud = Cloud(clock, streams, cfg, table, bus)
        lay = cfg.layout
        self.active = tuple(z for z in lay.zones if z not in lay.joining_zones)
        self.centres = {z: lay.zone_positions_m[z] for z in self.active}
        sites = {z: Site(z, *self.centres[z], lay.zone_radius_m) for z in self.active}
        self.records: list[TaskRecord] = []
        self.car_drops: list[CarDrop] = []
        self.created: list[TaskId] = []
        ledger: dict[tuple[str, object], TaskRecord] = {}

        def placement(z: str) -> Placement:
            if method == "greedy":
                return Greedy(cfg)
            if method == "random":
                return Random(cfg, streams, z)
            return method(cfg, streams, z)  # type: ignore[operator]

        self.zones = {
            z: Zone(
                z,
                clock,
                streams,
                cfg,
                table,
                self.wan,
                self.cloud,
                placement(z),
                self.scenario.deadlines,
                hw_name=self.scenario.fog[z],
                bus=bus,
                start_sites=tuple(s for o, s in sites.items() if o != z),
                neighbour_order=[
                    int(i) for i in streams.generator("neighbour_order", z).permutation(POSITIONS)
                ]
                if shuffle_neighbours
                else None,
                fog_classes=self.scenario.fog,
                ledger=ledger,
                on_close=self.records.append,
            )
            for z in self.active
        }
        for zone in self.zones.values():
            zone.peers = self.zones
            attach = getattr(zone._placement, "attach", None)
            if attach is not None:
                attach(zone)
        self.fed = fed if fed is not None else FedState()
        if cfg.ablation.federated != "none":  # 13.7: the cloud's rounds and each zone's client
            self.fed_server = FedServer(clock, cfg, self.cloud.mqtt, self.fed)
            for z, zone in self.zones.items():
                zone.fl = FedClient(
                    z,
                    clock,
                    streams,
                    cfg,
                    zone.mqtt,
                    zone._cloud_path,
                    self.fed_server,
                    zone._placement,
                    alive=_alive(zone),
                )
        self.grid = RoadGrid.from_area(lay.area_m, cfg.cars.grid.block_m)
        hot_nodes = self.grid.within(lay.zone_positions_m["z1"], lay.zone_radius_m)
        rate_fleet = n_cars if n_cars is not None else cfg.cars.count[0]  # the fleet λ_car is set for (18)
        fleet = max(1, round(rate_fleet * cfg.sweep.cars))  # 16.4: more or fewer cars at the same λ_car (Q48)
        self.h = cfg.cars.h_hot[self.scenario.mobility]  # Q30: calibrated so z1 = 1.6 x the mean
        n_hot = round(self.h * fleet)
        speeds = cfg.cars.speed_low_mps if self.scenario.mobility == "low" else cfg.cars.speed_high_mps
        est = PathEstimates(cfg, StateStore("car", clock, 1.0, {}, 0.0))
        self._fastest = {
            t: tt.input_bits / shannon_rate(MIN_DISTANCE, cfg.radio)
            + min(r.mean for q in ("gpu", "cpu") if (r := cfg.time_table.row(t, cfg.tof.strongest_class, q)))
            + est.t_ret_fog()
            for t, tt in cfg.task_types.items()
        }
        if mover is None and cfg.map.kind == "trace":  # a trace map: recorded vehicles (mobility/traces.py)
            mover = trace_movers(cfg, scenario, clock, fleet, streams)
        self.apps: list[CarApp] = []
        for i in range(fleet):
            car_id = f"c{i:03d}"
            hot = i < n_hot
            if mover is not None:
                m = mover(car_id, hot)
            else:
                rng = streams.generator("mobility", car_id)
                m = Walker(clock, self.grid, rng, speeds, cfg.cars.grid, hot_nodes if hot else None)
            app = CarApp(car=None, mover=m, hotspot=hot)  # type: ignore[arg-type]
            app.car = Car(
                car_id,
                cfg,
                self.scenario,
                streams,
                clock,
                m.position(),
                functools.partial(self._task, app),
                fleet=rate_fleet,
                coverage=cfg.cars.coverage[self.scenario.mobility],
            )
            self.apps.append(app)
        self._period = cfg.cars.gps_period
        clock.schedule(clock.now, self._tick)
        self._bits = {"wan": 0.0, **{f"backhaul-{z}": 0.0 for z in self.zones}}
        self._refused = {z: 0 for z in self.zones}
        if logging:
            clock.schedule(clock.now, self._sample)

    # --- the GPS period: move, attach, GPS ------------------------------------------------------------------

    def _tick(self) -> None:
        now = self.clock.now
        lay = self.cfg.layout
        for app in self.apps:
            pos = app.mover.position(now)
            app.car.position = pos
            z = choose_zone(pos, app.serving, self.centres, lay.zone_radius_m, lay.handover_hysteresis_m)
            if z != app.serving:
                self._switch(app, z)
            self._give_up(app, now)
            vx, vy = app.mover.velocity(now)
            speed = math.hypot(vx, vy)
            if self._logging:
                self._position_row(app, now, pos, vx, vy, speed)
            if app.serving is not None:
                self.zones[app.serving].gps(app.car.car_id, pos[0], pos[1], vx, vy, now)
        self.clock.schedule(now + self._period, self._tick)

    def _position_row(
        self, app: CarApp, now: float, pos: tuple[float, float], vx: float, vy: float, speed: float
    ) -> None:
        self.log.add(
            "positions",
            now,
            car_id=app.car.car_id,
            x_m=pos[0],
            y_m=pos[1],
            speed_mps=speed,
            heading_x=vx / speed if speed else 0.0,
            heading_y=vy / speed if speed else 0.0,
            zone=app.serving or "",
        )

    def _rate(self, app: CarApp, zone: str) -> float:
        return shannon_rate(math.dist(app.car.position, self.centres[zone]), self.cfg.radio)

    def _switch(self, app: CarApp, new: str | None) -> None:
        """A handover or a gap: uploads in flight to the old zone are cut (9.7) and held; the new zone gets
        the attach and the held frames."""
        old = app.serving
        kind = "attach" if old is None else ("gap" if new is None else "handover")
        self.log.add(
            "events",
            self.clock.now,
            car_id=app.car.car_id,
            kind=kind,
            zone_from=old or "",
            zone_to=new or "",
            task_id="",
        )
        if old is not None:
            for tid, zone in list(app.uploading.items()):
                if zone != old:
                    continue
                del app.uploading[tid]
                if self.zones[old].cut_upload(tid):
                    app.held[tid] = app.car._tasks[tid]  # cut: the car keeps the frame (9.7.2)
                    self.log.add(
                        "events",
                        self.clock.now,
                        car_id=app.car.car_id,
                        kind="upload_cut",
                        zone_from=old,
                        zone_to=new or "",
                        task_id=str(tid),
                    )
                # else: its last bit was sent, it arrives there and that zone is its anchor
        app.serving = new
        if new is not None:
            self.zones[new].attach(app.car, math.dist(app.car.position, self.centres[new]))
            for tid in list(app.held):
                self._upload(app, app.held.pop(tid))

    # --- tasks: upload now, or hold the frame (9.7) ---------------------------------------------------------

    def _task(self, app: CarApp, task: Task) -> None:
        self.created.append(task.task_id)
        if app.serving is None:
            app.held[task.task_id] = task  # in a gap: keep the frame
            app.uncovered.add(task.task_id)
        else:
            self._upload(app, task)

    def _upload(self, app: CarApp, task: Task) -> None:
        if self._hopeless(app, task, self.clock.now):
            self._car_drop(app, task, self.clock.now)
            return
        assert app.serving is not None
        app.uploading[task.task_id] = app.serving
        self.zones[app.serving].upload(task, self._rate(app, app.serving))

    def _hopeless(self, app: CarApp, task: Task, now: float) -> bool:
        """9.7.3: hard: the budget is below the fastest possible upload + run + return; soft: past D +
        L_max."""
        if task.cls == "hard":
            return app.car.budget(task, now) < self._fastest[task.task_type]
        return now > task.created + task.deadline + task.l_max

    def _give_up(self, app: CarApp, now: float) -> None:
        for tid, task in list(app.held.items()):
            if self._hopeless(app, task, now):
                del app.held[tid]
                self._car_drop(app, task, now)

    def _car_drop(self, app: CarApp, task: Task, now: float) -> None:
        kind = "uncovered" if task.task_id in app.uncovered else "gave_up"
        self.car_drops.append(CarDrop(task, now, kind))
        self.log.add(
            "events",
            now,
            car_id=app.car.car_id,
            kind="uncovered" if kind == "uncovered" else "car_drop",  # Q29: apart from method drops
            zone_from=app.serving or "",
            zone_to="",
            task_id=str(task.task_id),
        )

    # --- logs (16.3, METRICS.md, Q28) ----------------------------------------------------------------------

    def _sample(self) -> None:
        """Every state period: per zone and slot type (queues, busy slots, refusals, Ŵ_WAN) and per pipe
        (wait, bits pushed, TI over the period)."""
        now, period = self.clock.now, self.cfg.stateplane.state_period
        for z, zone in self.zones.items():
            refused = zone.executor.refused - self._refused[z]
            self._refused[z] = zone.executor.refused
            for q, s in zone.executor.snapshot().items():
                self.log.add(
                    "zones",
                    now,
                    zone=z,
                    slot_type=q,
                    rho=s.n_busy / s.c,
                    queue_hard=s.n_hard,
                    queue_soft=s.n_soft,
                    busy=s.n_busy,
                    refusals=refused,
                    wan_wait_est_s=zone.store.estimate(),
                )
        pipes = {"wan": self.wan, **{f"backhaul-{z}": zone.backhaul for z, zone in self.zones.items()}}
        for name, pipe in pipes.items():
            bits = pipe.bits_sent - self._bits[name]
            self._bits[name] = pipe.bits_sent
            assert pipe.bandwidth is not None
            self.log.add(
                "pipes",
                now,
                pipe=name,
                wait_s=pipe.wait_at(now),
                bits=bits,
                ti=bits / pipe.bandwidth / period,
            )
        self.clock.schedule(now + period, self._sample)

    def _task_rows(self) -> None:
        record_rows(self.log, self.cfg, self.records)

    def _decision_rows(self) -> None:
        """One row per decision (16.3, PLAN M4.1): x_<input> for the 48 inputs in the order of 11.1,
        masked_<option> (the mask's reason, empty when open) and the action, for M5's demonstrations and the
        viewer."""
        for zone in self.zones.values():
            for d in zone.decisions:
                self.log.add(
                    "decisions",
                    d.time,
                    anchor=d.anchor,
                    task_id=str(d.task_id),
                    attempt=d.attempt,
                    kind=d.kind,
                    action=OPTIONS[d.action],
                    model_version=d.model_version[0],  # 13.7.5: the FedAvg version it used
                    local_updates=d.model_version[1],
                    **{f"x_{n}": x for n, x in zip(INPUT_NAMES, d.inputs, strict=True)},
                    **{f"masked_{o}": m or "" for o, m in zip(OPTIONS, d.masked, strict=True)},
                )

    def _transition_rows(self) -> None:
        """One row per transition in the replay buffer (11.3, PLAN M4.3): its decision and the next one at the
        same anchor (their inputs are in decisions.parquet), Δt, the reward and the truncation flag."""
        for zone in self.zones.values():
            for t in zone.transitions.replay:
                self.log.add(
                    "transitions",
                    t.time,
                    anchor=t.anchor,
                    task_id=str(t.task_id),
                    attempt=t.attempt,
                    action=OPTIONS[t.a],
                    reward=t.r,
                    dt_s=t.dt,
                    next_task_id="" if t.next_key is None else str(t.next_key[0]),
                    next_attempt=None if t.next_key is None else t.next_key[1],
                    truncated=t.truncated,
                )

    def write(self, out_dir: Path, extra: Mapping[str, Any] | None = None) -> Path:
        """results/<run_id>/ (METRICS.md): the Parquet files, run.json (with `extra`), points.lp."""
        self._task_rows()
        self._decision_rows()
        self._transition_rows()
        info = {
            "scenario": self.scenario.name,
            "seed": self.log.seed,
            "seconds": self.seconds,
            "fleet": len(self.apps),
            "hotspot_share_h": self.h,
            **(extra or {}),
        }
        return self.log.write(out_dir, info)

    # --- running --------------------------------------------------------------------------------------------

    def start(self, seconds: float) -> City:
        """The cars make tasks until `seconds` (simulated); the caller runs the clock."""
        for app in self.apps:
            app.car.start(until=seconds)
        self.seconds = seconds
        return self

    def run(self, seconds: float) -> City:
        self.start(seconds)
        self.clock.run_until(seconds + DRAIN)
        self.end()
        return self

    def end(self) -> None:
        """The episode ends (11.3.4); frames the cars still hold were given up."""
        for zone in self.zones.values():
            zone.transitions.end_episode()  # 11.3.4: the last transitions are truncated, not terminal
            end = getattr(zone._placement, "end_episode", None)
            if end is not None:
                end()  # the online learner's last samples of this episode
        for app in self.apps:  # frames still held at the end were given up (the budget is long gone)
            for task in app.held.values():
                self.car_drops.append(CarDrop(task, self.clock.now))
            app.held.clear()
