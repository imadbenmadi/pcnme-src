"""Config loader and derived values (system-design 18).

`load_config` reads `config/default.yaml` into typed, frozen dataclasses and computes the derived values of
section 18 (tag C) the same way as `tools/calc_defaults.py`. Every key is required and every unknown key is
refused, so a missing or misspelled key fails at load time with its dotted path (`ConfigError.key`).

Units are converted here, at the edge (CLAUDE.md): seconds, bits, bits per second, watts, joules, metres,
metres per second, and linear gains. KB in the config are 1 000 bytes.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType, TracebackType
from typing import Any, Literal, TypeVar, cast

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "default.yaml"

SlotType = Literal["gpu", "cpu"]
DeadlineMode = Literal["loose", "tight"]
TaskClass = Literal["hard", "soft"]
Mobility = Literal["low", "high"]

SLOT_TYPES: tuple[SlotType, ...] = ("gpu", "cpu")
DEADLINE_MODES: tuple[DeadlineMode, ...] = ("loose", "tight")
CLOUD = "cloud"  # the hardware class of the cloud (system-design 3); every other class is a fog class

# Unit conversions (not model numbers).
_BITS_PER_KB = 8_000
_J_PER_NJ = 1e-9
_MPS_PER_KMH = 1_000 / 3_600

# system-design 18 (Links): B_WAN is set from the cloud-eligible bits per second at S2.
_WAN_CALIBRATION_SCENARIO = "S2"

K = TypeVar("K")
V = TypeVar("V")


class ConfigError(ValueError):
    """A config value is missing, misspelled, unknown, of the wrong type or out of range."""

    def __init__(self, key: str, problem: str) -> None:
        super().__init__(f"config key '{key}': {problem}")
        self.key = key


# --- Reading YAML -------------------------------------------------------------------------------------------

# YAML 1.2 floats. PyYAML follows YAML 1.1, which reads 40.0e6 or 1e9 (no exponent sign) as strings.
# The pattern needs a dot or an exponent, so integers stay integers.
_FLOAT_12 = re.compile(r"^[-+]?(?:(?:\d[\d_]*\.[\d_]*|\.\d[\d_]*)(?:[eE][-+]?\d+)?|\d[\d_]*[eE][-+]?\d+)$")


class _Yaml12Loader(yaml.SafeLoader):
    pass


_Yaml12Loader.add_implicit_resolver("tag:yaml.org,2002:float", _FLOAT_12, list("-+0123456789."))


def load_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file with YAML 1.2 float rules (safe loader: plain data only)."""
    data = yaml.load(path.read_text(encoding="utf-8"), Loader=_Yaml12Loader)
    if not isinstance(data, dict):
        raise ConfigError("<root>", f"{path} must hold a mapping, got {_kind(data)}")
    return data


def _kind(value: object) -> str:
    return "nothing" if value is None else type(value).__name__


def _frozen(items: Mapping[K, V]) -> Mapping[K, V]:
    return MappingProxyType(dict(items))


class _Node:
    """One mapping of the YAML tree. Every key must be read; `done` refuses the keys nobody read.

    Used as a context manager: leaving the `with` block without an error calls `done`.
    """

    def __init__(self, data: object, path: str) -> None:
        if not isinstance(data, dict):
            raise ConfigError(path, f"must be a mapping, got {_kind(data)}")
        for k in data:
            if not isinstance(k, str):
                raise ConfigError(f"{path}.{k}" if path else str(k), "keys must be text")
        self._data: dict[str, object] = data
        self.path = path
        self._read: set[str] = set()

    def __enter__(self) -> _Node:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        if exc_type is None:
            self.done()

    def key(self, name: str) -> str:
        return f"{self.path}.{name}" if self.path else name

    def names(self) -> list[str]:
        return list(self._data)

    def has(self, name: str) -> bool:
        return name in self._data

    def raw(self, name: str) -> object:
        if name not in self._data:
            unread = [k for k in self._data if k not in self._read]
            close = difflib.get_close_matches(name, unread, n=1, cutoff=0.6)
            hint = f" (found '{close[0]}': misspelled?)" if close else ""
            raise ConfigError(self.key(name), f"missing{hint}")
        self._read.add(name)
        return self._data[name]

    def done(self) -> None:
        unread = [k for k in self._data if k not in self._read]
        if unread:
            raise ConfigError(self.key(unread[0]), "unknown key (misspelled, or not in system-design 18?)")

    def node(self, name: str) -> _Node:
        return _Node(self.raw(name), self.key(name))

    def number(
        self, name: str, *, gt: float | None = None, ge: float | None = None, le: float | None = None
    ) -> float:
        return _number(self.raw(name), self.key(name), gt=gt, ge=ge, le=le)

    def integer(self, name: str, *, ge: int = 0) -> int:
        value = self.raw(name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(self.key(name), f"must be a whole number, got {_kind(value)} {value!r}")
        if value < ge:
            raise ConfigError(self.key(name), f"must be >= {ge}, got {value}")
        return value

    def text(self, name: str, choices: tuple[str, ...] | None = None) -> str:
        value = self.raw(name)
        if not isinstance(value, str):
            raise ConfigError(self.key(name), f"must be text, got {_kind(value)} {value!r}")
        if choices is not None and value not in choices:
            raise ConfigError(self.key(name), f"must be one of {', '.join(choices)}; got {value!r}")
        return value

    def flag(self, name: str) -> bool:
        value = self.raw(name)
        if not isinstance(value, bool):
            raise ConfigError(self.key(name), f"must be true or false, got {_kind(value)} {value!r}")
        return value

    def marker(self, name: str, expected: str) -> None:
        """A value computed by the code (tag C in system-design 18): the config must say so, nothing else."""
        value = self.raw(name)
        if value != expected:
            raise ConfigError(
                self.key(name), f"is computed by the loader: must be {expected!r}, got {value!r}"
            )

    def items(self, name: str) -> list[object]:
        value = self.raw(name)
        if not isinstance(value, list) or not value:
            raise ConfigError(self.key(name), f"must be a non-empty list, got {_kind(value)} {value!r}")
        return value

    def numbers(self, name: str, *, gt: float | None = None, ge: float | None = None) -> tuple[float, ...]:
        return tuple(
            _number(v, f"{self.key(name)}[{i}]", gt=gt, ge=ge) for i, v in enumerate(self.items(name))
        )

    def interval(self, name: str) -> tuple[float, float]:
        """A uniform range [low, high] with 0 <= low <= high."""
        values = self.numbers(name, ge=0.0)
        if len(values) != 2 or values[0] > values[1]:
            raise ConfigError(self.key(name), f"must be [low, high] with low <= high, got {list(values)}")
        return values[0], values[1]

    def texts(self, name: str) -> tuple[str, ...]:
        out = []
        for i, v in enumerate(self.items(name)):
            if not isinstance(v, str):
                raise ConfigError(f"{self.key(name)}[{i}]", f"must be text, got {_kind(v)} {v!r}")
            out.append(v)
        return tuple(out)


def _number(
    value: object, key: str, *, gt: float | None = None, ge: float | None = None, le: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(key, f"must be a number, got {_kind(value)} {value!r}")
    x = float(value)
    if gt is not None and not x > gt:
        raise ConfigError(key, f"must be > {gt}, got {x}")
    if ge is not None and not x >= ge:
        raise ConfigError(key, f"must be >= {ge}, got {x}")
    if le is not None and not x <= le:
        raise ConfigError(key, f"must be <= {le}, got {x}")
    return x


def _fraction(node: _Node, name: str) -> float:
    return node.number(name, ge=0.0, le=1.0)


def _db_to_linear(db: float) -> float:
    return float(10 ** (db / 10))


# --- Sections -----------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Layout:
    """Zone layout (system-design 18, Layout; 7.5)."""

    area_m: tuple[float, float]
    zone_radius_m: float
    zone_positions_m: Mapping[str, tuple[float, float]]
    joining_zones: tuple[str, ...]
    l_nb_m: float
    handover_hysteresis_m: float

    @property
    def zones(self) -> tuple[str, ...]:
        """Every zone, in config order, the joining ones included."""
        return tuple(self.zone_positions_m)

    @property
    def active_zones(self) -> tuple[str, ...]:
        """The zones online at the start (every zone but the joining ones)."""
        return tuple(z for z in self.zone_positions_m if z not in self.joining_zones)


@dataclass(frozen=True, slots=True)
class Cars:
    count: tuple[int, int]
    gps_period: float
    speed_low_mps: tuple[float, ...]
    speed_high_mps: tuple[float, ...]
    hotspot_share: float
    grid: Grid
    calibration: Calibration
    coverage: Mapping[str, float]  # per mobility: the share of task creations with coverage (Q29, C)
    h_hot: Mapping[str, float]  # per mobility: the share of cars on z1's roads (Q30, C)


@dataclass(frozen=True, slots=True)
class Calibration:
    seconds: float
    seed: int


@dataclass(frozen=True, slots=True)
class Grid:
    """The dev map: the VFC grid (system-design 16.2; stand-ins for lights and stops: QUESTIONS Q24)."""

    block_m: float
    complex: bool
    light_cycle_s: float
    stop_probability: float
    stop_s: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Radio:
    """Radio uplink (system-design 4.2, 18; CHANGES C1). Gains are linear, noise in W/Hz."""

    bandwidth_hz: float
    tx_power_w: float
    gain_tx: float
    gain_rx: float
    noise_w_per_hz: float
    carrier_hz: float
    uplink_delay: tuple[float, float]
    downlink_delay: tuple[float, float]


@dataclass(frozen=True, slots=True)
class Links:
    """Backhaul and WAN (system-design 4.2). B_WAN is derived: `Derived.b_wan`."""

    backhaul_bw: float
    backhaul_delay: tuple[float, float]
    wan_delay: tuple[float, float]
    broker_extra_delay: float


@dataclass(frozen=True, slots=True)
class TaskType:
    """One task type (system-design 14.1, 18). Deadlines are resolved: T2's tight D is a number here."""

    name: str
    model: str
    cls: TaskClass
    share: float
    input_bits: float
    result_bits: float
    deadline: Mapping[DeadlineMode, float]
    l_max: Mapping[DeadlineMode, float]


@dataclass(frozen=True, slots=True)
class HardwareClass:
    """Slots, queues and powers of one hardware class (system-design 8.1, 8.2, 18)."""

    name: str
    c_gpu: int
    c_cpu: int
    queue: Mapping[SlotType, int]
    p_dyn_w: Mapping[SlotType, float]
    p_idle_w: float

    @property
    def is_cloud(self) -> bool:
        return self.name == CLOUD

    @property
    def slot_types(self) -> tuple[SlotType, ...]:
        return tuple(q for q in SLOT_TYPES if self.slots(q) > 0)

    def slots(self, q: SlotType) -> int:
        return self.c_gpu if q == "gpu" else self.c_cpu


@dataclass(frozen=True, slots=True)
class TimeRow:
    """One time-table row (system-design 14.4), in seconds."""

    mean: float
    p5: float
    p95: float
    t_abort: float
    p_dyn_w: float  # W: measured energy per run / mean (12.2); without a measurement, the slot's power (18)
    p5_measured: bool = False  # False: the placeholder factor filled p5 (QUESTIONS Q2, CHANGES C5)
    energy_measured: bool = False


@dataclass(frozen=True, slots=True)
class TimeTable:
    """Run times per (task type, hardware class, slot type). A missing row = cannot run there (14.4)."""

    rows: Mapping[tuple[str, str, SlotType], TimeRow]

    def row(self, task: str, hw: str, q: SlotType) -> TimeRow | None:
        return self.rows.get((task, hw, q))

    def slot_types(self, task: str, hw: str) -> tuple[SlotType, ...]:
        return tuple(q for q in SLOT_TYPES if (task, hw, q) in self.rows)

    def fastest(self, task: str, hw: str) -> tuple[SlotType, TimeRow]:
        """The slot type with the lowest mean run (ties: GPU first)."""
        options = [(q, row) for q in SLOT_TYPES if (row := self.row(task, hw, q)) is not None]
        if not options:
            raise KeyError(f"{task} cannot run on {hw}")
        return min(options, key=lambda option: option[1].mean)


@dataclass(frozen=True, slots=True)
class Energy:
    """Energy constants (system-design 12, 18). Per-bit energies are in J/bit."""

    pue_fog: float
    pue_cloud: float
    pue_network: float
    e_bh_device: float
    e_wan_device: float
    e_down_device: float
    car_tx_w: float
    reference_class: str

    @property
    def e_bh(self) -> float:
        """Backhaul J/bit, x PUE_network (18)."""
        return self.e_bh_device * self.pue_network

    @property
    def e_wan(self) -> float:
        """WAN J/bit, x PUE_network (18)."""
        return self.e_wan_device * self.pue_network

    @property
    def e_down(self) -> float:
        """Radio downlink J/bit. Not x PUE_network: the access point is part of the edge node (Q3)."""
        return self.e_down_device

    def pue(self, hw: HardwareClass) -> float:
        return self.pue_cloud if hw.is_cloud else self.pue_fog


@dataclass(frozen=True, slots=True)
class R3:
    """9.2 R3, event-driven state: publish when a queue changed by delta, at most every min_interval, at least
    every heartbeat (an extension, off by default; QUESTIONS Q47 for delta)."""

    enabled: bool
    delta: int
    min_interval: float
    heartbeat: float


@dataclass(frozen=True, slots=True)
class StatePlane:
    state_period: float
    stale_after: float
    wan_ewma_eta: float
    r3: R3


@dataclass(frozen=True, slots=True)
class Sweep:
    """system-design 16.4 sensitivity factors (1 = the design); applied after the calibration (Q48)."""

    arrival_rate: float
    deadline: float
    input_size: float
    cars: float
    fog_capacity: float
    wan_bandwidth: float

    @property
    def is_default(self) -> bool:
        return all(getattr(self, f) == 1.0 for f in self.__slots__)


@dataclass(frozen=True, slots=True)
class Ablation:
    """system-design 16.4 switches; every default (true) is the design itself."""

    neighbours: bool
    predictor: bool
    result_forwarding: bool
    tof: bool
    expert: str  # keep | fade | clear
    online: bool
    federated: str  # none | fedavg | finetune (13.7)


@dataclass(frozen=True, slots=True)
class Scheduler:
    n_res: int
    n_head: int
    t_age: float
    probe_timeout_fog: float
    probe_timeout_cloud: float
    t_keep: float
    retries_hard: int
    retries_soft: int


@dataclass(frozen=True, slots=True)
class Timing:
    kappa_up: float
    m_wd_fog: float
    m_wd_cloud: float
    quantile_low: float
    quantile_high: float
    t_ack: float
    t_leave: float
    gps_expiry: float
    reward_grace_g: float
    encode: float  # the car's encode time, inside L; the upload starts after it (14.3, QUESTIONS Q14)


@dataclass(frozen=True, slots=True)
class Tof:
    """TOF-Broker (system-design 7.1)."""

    alpha: float
    alpha_sweep: tuple[float, ...]
    strongest_class: str


@dataclass(frozen=True, slots=True)
class Reward:
    """Reward constants (system-design 11.4). w, the time weight (the energy weight is 1 - w): the median knee
    weight w* (13.3) once M5 computes it; until then a stand-in from the config (QUESTIONS Q32)."""

    r_ok: float
    c_pen: float
    w3: float
    c_drop: float
    w: float


@dataclass(frozen=True, slots=True)
class EpsilonSchedule:
    """Linear decay from `start` to `end` over the first `fraction` of the budget."""

    start: float
    end: float
    fraction: float


@dataclass(frozen=True, slots=True)
class Ppo:
    clip: float
    lr: float
    gae_lambda: float
    epochs: int
    minibatch: int
    rollout: int  # decisions per zone between two updates (M7)
    vf_coef: float
    ent_coef: float


@dataclass(frozen=True, slots=True)
class Rl:
    gamma_per_tau: float
    tau: float
    hidden: tuple[int, ...]
    dueling: bool
    double: bool
    optimizer: Literal["adam"]
    lr: float
    batch: int
    replay_agent: int
    target_update_every: int
    updates_per_transition: float
    epsilon_online: float
    epsilon_baselines: EpsilonSchedule
    loss: Literal["mse", "huber"]
    lstm_history_h: int
    ppo: Ppo


@dataclass(frozen=True, slots=True)
class Per:
    """Prioritized replay (system-design 13.5, 18)."""

    alpha: float
    beta0: float
    beta_final: float
    eps_demo: float
    eps_agent: float


@dataclass(frozen=True, slots=True)
class Dqfd:
    n_step: int
    lambda_n: float
    lambda_margin: float
    lambda_l2: float
    margin: float
    per: Per
    pretrain_updates: int
    eval_every: int  # held-out expert agreement every this many updates (M6.4)
    patience: int  # early stop after this many measurements without a rise
    holdout_share: float  # share of the demonstration windows held out


@dataclass(frozen=True, slots=True)
class Nsga2:
    """NSGA-II (system-design 13.2, 18). The mutation rate is 1 / number of genes, set per window."""

    population: int
    generations: int
    crossover_prob: float
    t_win: float
    t_warmup: float
    windows_per_scenario: int
    expert_filter_margin: float
    knee_scenarios: tuple[str, ...]  # the knee reference's scenarios (Q45)
    knee_seeds: int  # ... and how many of the first evaluation seeds


@dataclass(frozen=True, slots=True)
class FastMode:
    episode_length: float
    eval_seeds: int
    testbed_seeds: int
    train_decisions: int  # the learning methods' training budget in decisions (16.1; QUESTIONS Q41)
    early_decisions: int  # N of early-stage performance (16.3; QUESTIONS Q46)
    seed_split: Mapping[str, range]


TESTBED_ACTIONS = ("start", "kill", "restart")  # docker compose verbs the runner applies (15.7)


@dataclass(frozen=True, slots=True)
class TestbedEvent:
    """A scheduled change on the testbed (15.7): start a joining zone, kill a zone, restart the broker."""

    at_s: float  # s after the run starts
    action: str  # one of TESTBED_ACTIONS
    service: str  # the compose service


@dataclass(frozen=True, slots=True)
class Testbed:
    drain_s: float  # s after the last arrival before the run ends (as the fast-mode city)
    events: tuple[TestbedEvent, ...]
    zone_cpus: float = 1.0  # 15.5: a zone's --cpus
    zone_cpus_learning: float = 2.0  # 15.5, Q62: a learning zone's, its trainer process included
    trainer_sync_s: float = 0.5  # Q62: how often the trainer's newest weights go to the zone
    preflight_s: float = 45.0  # the check run before a long batch
    preflight_max_no_ack: float = 0.02  # the largest share of a check run's tasks closed without an ack


@dataclass(frozen=True, slots=True)
class Scenario:
    """One scenario (system-design 16.2). `fog` gives every zone's fog class, joining zones included."""

    name: str
    rho_fog: float
    deadlines: DeadlineMode
    mobility: Mobility
    fog: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class FedAvg:
    t_fl_fast_mode: float
    t_fl_testbed: float
    t_fl_real_world: float
    upload_deadline: float
    finetune_k: int


@dataclass(frozen=True, slots=True)
class Derived:
    """Values computed when the config loads (tag C in system-design 18)."""

    mean_gpu_run: float  # s: the whole mix on the reference class's GPU slot (16.2)
    zone_capacity: float  # tasks/s: c_GPU / mean_gpu_run
    t_run_strong: Mapping[str, float]  # s: mean run on the strongest fog class, fastest slot type (7.1)
    b_wan: float  # bit/s (18, Links)
    arrival_rate_per_zone: Mapping[str, float]  # tasks/s, the city mean, per scenario (18, Workload)
    ti_wan: Mapping[str, float]  # WAN traffic intensity per scenario (16.2)
    e_ref: Mapping[str, float]  # J per task type (12.3)
    c_en_max: float  # the cap on energy ratios (12.3)


MAP_KINDS = ("grid", "trace")


@dataclass(frozen=True, slots=True)
class MapSpec:
    """One city map (system-design 16.2, 18): the VFC grid, built in code, or SUMO traces replayed
    (mobility/traces.py; LuST, Codeca et al. 2015). Paths are under the data directory (data/DATA.md)."""

    name: str
    kind: str  # grid | trace
    source: str = ""  # trace maps: the SUMO scenario folder
    center_lonlat: tuple[float, float] = (0.0, 0.0)  # trace maps: the crop's centre
    crop_m: float = 0.0  # trace maps: the square crop's side, the layout's area
    fcd_period_s: float = 0.0  # trace maps: SUMO's step and the trace's sample period
    warmup_s: float = 0.0  # trace maps: SUMO time before the trace window (the network fills)
    trace_s: float = 0.0  # trace maps: the length of each time of day's trace
    time_of_day_s: Mapping[str, float] = field(default_factory=dict)  # name -> s after midnight
    scenario_time: Mapping[str, str] = field(default_factory=dict)  # scenario -> time of day


@dataclass(frozen=True, slots=True)
class Config:
    layout: Layout
    cars: Cars
    radio: Radio
    links: Links
    task_types: Mapping[str, TaskType]  # enabled types, config order
    disabled_task_types: tuple[str, ...]
    hardware: Mapping[str, HardwareClass]
    time_table: TimeTable
    energy: Energy
    stateplane: StatePlane
    scheduler: Scheduler
    timing: Timing
    tof: Tof
    reward: Reward
    rl: Rl
    dqfd: Dqfd
    nsga2: Nsga2
    fast_mode: FastMode
    testbed: Testbed
    maps: Mapping[str, MapSpec]
    map: MapSpec  # the active map (train.py / evaluate.py --maps)
    scenarios: Mapping[str, Scenario]
    fedavg: FedAvg
    derived: Derived
    ablation: Ablation
    sweep: Sweep

    def is_boulder(self, task: str, mode: DeadlineMode) -> bool:
        """system-design 7.1: boulder iff T_run_strong >= alpha x D."""
        return _is_boulder(
            self.derived.t_run_strong[task], self.tof.alpha, self.task_types[task].deadline[mode]
        )

    def arrival_rate_per_car(self, scenario: str, n_cars: int) -> float:
        """lambda_car = rho_fog x c_GPU / (mean GPU run x cars per zone) (system-design 18, Workload)."""
        if n_cars <= 0:
            raise ValueError(f"n_cars must be > 0, got {n_cars}")
        cars_per_zone = n_cars / len(self.layout.active_zones)
        return self.derived.arrival_rate_per_zone[scenario] / cars_per_zone


def _is_boulder(t_run_strong: float, alpha: float, deadline: float) -> bool:
    return t_run_strong >= alpha * deadline  # system-design 7.1 step 1


# --- Loading ------------------------------------------------------------------------------------------------


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load a config file and compute its derived values."""
    return config_from_mapping(load_yaml(path))


def config_from_mapping(data: Mapping[str, object]) -> Config:
    """Build a Config from already-parsed YAML data (tests edit a copy of the default)."""
    root = _Node(dict(data), "")
    with root:
        layout = _layout(root.node("layout"))
        cars = _cars(root.node("cars"))
        radio = _radio(root.node("radio"))
        links = _links(root.node("links"))
        hardware = _hardware(root.node("hardware"))
        energy = _energy(root.node("energy"), hardware)
        tof = _tof(root.node("tof"), hardware)
        types_node = root.node("task_types")
        type_specs, disabled = _task_type_specs(types_node)
        time_table = _time_table(root.node("time_table_placeholder"), type_specs, hardware)
        t_run_strong = _t_run_strong(type_specs, time_table, tof.strongest_class)
        task_types = _resolve_task_types(type_specs, t_run_strong, types_node.path)
        scenarios = _scenarios(root.node("scenarios"), layout, hardware)
        config = Config(
            layout=layout,
            cars=cars,
            radio=radio,
            links=links,
            task_types=task_types,
            disabled_task_types=disabled,
            hardware=hardware,
            time_table=time_table,
            energy=energy,
            stateplane=_stateplane(root.node("stateplane")),
            scheduler=_scheduler(root.node("scheduler")),
            timing=_timing(root.node("timing")),
            tof=tof,
            reward=_reward(root.node("reward")),
            rl=_rl(root.node("rl")),
            dqfd=_dqfd(root.node("dqfd")),
            nsga2=_nsga2(root.node("nsga2")),
            fast_mode=_fast_mode(root.node("fast_mode")),
            testbed=_testbed(root.node("testbed")),
            maps=(maps := _maps(root.node("maps"), set(scenarios))),
            map=_active_map(root, maps),
            scenarios=scenarios,
            fedavg=_fedavg(root.node("fedavg")),
            derived=_derive(layout, task_types, hardware, time_table, energy, tof, scenarios, t_run_strong),
            ablation=_ablation(root.node("ablation")),
            sweep=_sweep(root.node("sweep")),
        )
    return _apply_sweep(config)


def _layout(n: _Node) -> Layout:
    with n:
        area = n.numbers("area_m", gt=0.0)
        if len(area) != 2:
            raise ConfigError(n.key("area_m"), f"must be [width, height], got {list(area)}")
        positions: dict[str, tuple[float, float]] = {}
        with n.node("zone_positions_m") as zp:
            for zone in zp.names():
                xy = zp.numbers(zone)
                if len(xy) != 2:
                    raise ConfigError(zp.key(zone), f"must be [x, y], got {list(xy)}")
                positions[zone] = (xy[0], xy[1])
        joining = n.texts("joining_zones")
        for zone in joining:
            if zone not in positions:
                raise ConfigError(n.key("joining_zones"), f"{zone!r} is not in zone_positions_m")
        if len(set(joining)) == len(positions):
            raise ConfigError(n.key("joining_zones"), "at least one zone must be active at the start")
        return Layout(
            area_m=(area[0], area[1]),
            zone_radius_m=n.number("zone_radius_m", gt=0.0),
            zone_positions_m=_frozen(positions),
            joining_zones=joining,
            l_nb_m=n.number("l_nb_m", ge=0.0),
            handover_hysteresis_m=n.number("handover_hysteresis_m", ge=0.0),
        )


def _calibration(n: _Node) -> Calibration:
    with n:
        return Calibration(seconds=n.number("seconds", gt=0.0), seed=n.integer("seed"))


def _calibrated(n: _Node) -> dict[str, Mapping[str, float]]:
    """cars.calibrated (tag C, Q29, Q30): per mobility, coverage and h_hot."""
    out: dict[str, Mapping[str, float]] = {}
    with n:
        for name in ("coverage", "h_hot"):
            with n.node(name) as c:
                out[name] = _frozen({m: c.number(m, ge=0.0, le=1.0) for m in ("low", "high")})
    return out


def _grid(n: _Node) -> Grid:
    with n:
        stop = n.numbers("stop_s", ge=0.0)
        if len(stop) != 2 or stop[0] > stop[1]:
            raise ConfigError(n.key("stop_s"), f"must be [shortest, longest], got {list(stop)}")
        flag = n.raw("complex")
        if not isinstance(flag, bool):
            raise ConfigError(n.key("complex"), f"must be true or false, got {flag!r}")
        return Grid(
            block_m=n.number("block_m", gt=0.0),
            complex=flag,
            light_cycle_s=n.number("light_cycle_s", gt=0.0),
            stop_probability=_fraction(n, "stop_probability"),
            stop_s=(stop[0], stop[1]),
        )


def _cars(n: _Node) -> Cars:
    with n:
        count = n.items("count")
        if len(count) != 2 or not all(isinstance(c, int) and not isinstance(c, bool) for c in count):
            raise ConfigError(n.key("count"), f"must be [fewest, most] whole numbers, got {count}")
        low, high = cast(int, count[0]), cast(int, count[1])
        if not 0 < low <= high:
            raise ConfigError(n.key("count"), f"must satisfy 0 < fewest <= most, got {count}")
        with n.node("speed_kmh") as speeds:
            slow = tuple(v * _MPS_PER_KMH for v in speeds.numbers("low", gt=0.0))
            fast = tuple(v * _MPS_PER_KMH for v in speeds.numbers("high", gt=0.0))
        calibrated = _calibrated(n.node("calibrated"))
        return Cars(
            count=(low, high),
            gps_period=n.number("gps_period", gt=0.0),
            speed_low_mps=slow,
            speed_high_mps=fast,
            hotspot_share=_fraction(n, "hotspot_share"),
            grid=_grid(n.node("grid")),
            calibration=_calibration(n.node("calibration")),
            coverage=calibrated["coverage"],
            h_hot=calibrated["h_hot"],
        )


def _radio(n: _Node) -> Radio:
    with n:
        return Radio(
            bandwidth_hz=n.number("bandwidth", gt=0.0),
            tx_power_w=n.number("tx_power_w", gt=0.0),
            gain_tx=_db_to_linear(n.number("gain_tx_dbi")),
            gain_rx=_db_to_linear(n.number("gain_rx_dbi")),
            noise_w_per_hz=_db_to_linear(n.number("noise_dbm_per_hz") - 30),  # dBm -> dBW (CHANGES C1)
            carrier_hz=n.number("carrier_hz", gt=0.0),
            uplink_delay=n.interval("delay"),
            downlink_delay=n.interval("downlink_delay"),
        )


def _links(n: _Node) -> Links:
    with n:
        n.marker("wan_bw", "calibrated")  # system-design 18: B_WAN is derived
        return Links(
            backhaul_bw=n.number("backhaul_bw", gt=0.0),
            backhaul_delay=n.interval("backhaul_delay"),
            wan_delay=n.interval("wan_delay"),
            broker_extra_delay=n.number("broker_extra_delay", ge=0.0),
        )


@dataclass(frozen=True, slots=True)
class _TaskSpec:
    """A task type before its deadlines are resolved: a tight D may be `factor x T_run_strong` (18)."""

    name: str
    model: str
    cls: TaskClass
    share: float
    input_bits: float
    result_bits: float
    deadline: Mapping[DeadlineMode, float | tuple[Literal["x_T_run_strong"], float]]
    key: str


_T_RUN_STRONG_RULE = re.compile(r"^(\d+(?:\.\d+)?)x_T_run_strong$")


def _task_type_specs(n: _Node) -> tuple[dict[str, _TaskSpec], tuple[str, ...]]:
    with n:
        specs: dict[str, _TaskSpec] = {}
        disabled: list[str] = []
        for name in n.names():
            if name == "L_max":
                n.marker("L_max", "equal_to_D")  # system-design 2: L_max = D
                continue
            with n.node(name) as t:
                if t.has("enabled") and not t.flag("enabled"):
                    disabled.append(name)
                    continue
                specs[name] = _task_spec(t, name)
        if not specs:
            raise ConfigError(n.path, "no enabled task type")
        total = sum(s.share for s in specs.values())
        if abs(total - 1.0) > 1e-9:
            raise ConfigError(n.path, f"the shares of the enabled task types sum to {total}, not 1")
        return specs, tuple(disabled)


def _task_spec(t: _Node, name: str) -> _TaskSpec:
    deadline: dict[DeadlineMode, float | tuple[Literal["x_T_run_strong"], float]] = {}
    with t.node("deadline") as d:
        for mode in DEADLINE_MODES:
            value = d.raw(mode)
            if isinstance(value, str):
                match = _T_RUN_STRONG_RULE.match(value)
                if not match or float(match.group(1)) <= 0:
                    raise ConfigError(
                        d.key(mode), f"must be seconds or '<factor>x_T_run_strong', got {value!r}"
                    )
                deadline[mode] = ("x_T_run_strong", float(match.group(1)))
            else:
                deadline[mode] = _number(value, d.key(mode), gt=0.0)
    return _TaskSpec(
        name=name,
        model=t.text("model"),
        cls=cast(TaskClass, t.text("cls", ("hard", "soft"))),
        share=_fraction(t, "share"),
        input_bits=t.number("input_kb", gt=0.0) * _BITS_PER_KB,
        result_bits=t.number("result_kb", gt=0.0) * _BITS_PER_KB,
        deadline=deadline,
        key=t.path,
    )


def _resolve_task_types(
    specs: Mapping[str, _TaskSpec], t_run_strong: Mapping[str, float], path: str
) -> Mapping[str, TaskType]:
    out: dict[str, TaskType] = {}
    for name, s in specs.items():
        deadline: dict[DeadlineMode, float] = {}
        for mode, rule in s.deadline.items():
            # system-design 18 (Workload): T2's tight D = 1.1 x T_run_strong(T2)
            deadline[mode] = rule[1] * t_run_strong[name] if isinstance(rule, tuple) else rule
        frozen = _frozen(deadline)
        out[name] = TaskType(
            name=name,
            model=s.model,
            cls=s.cls,
            share=s.share,
            input_bits=s.input_bits,
            result_bits=s.result_bits,
            deadline=frozen,
            l_max=frozen,  # system-design 2: L_max = D
        )
    return _frozen(out)


def _hardware(n: _Node) -> Mapping[str, HardwareClass]:
    with n:
        classes: dict[str, HardwareClass] = {}
        for name in n.names():
            with n.node(name) as h:
                c_gpu, c_cpu = h.integer("c_gpu"), h.integer("c_cpu")
                counts = (c_gpu, c_cpu)
                present = tuple(q for q, c in zip(SLOT_TYPES, counts, strict=True) if c > 0)
                if not present:
                    raise ConfigError(h.path, "needs at least one GPU or CPU slot")
                with h.node("queue") as qn:
                    queue = {q: qn.integer(q, ge=1) for q in present}
                with h.node("p_dyn_w") as pn:
                    power = {q: pn.number(f"{q}_slot", gt=0.0) for q in present}
                classes[name] = HardwareClass(
                    name=name,
                    c_gpu=c_gpu,
                    c_cpu=c_cpu,
                    queue=_frozen(queue),
                    p_dyn_w=_frozen(power),
                    p_idle_w=h.number("p_idle_w", ge=0.0),
                )
        if CLOUD not in classes:
            raise ConfigError(n.key(CLOUD), "missing (the cloud's hardware class)")
        if len(classes) == 1:
            raise ConfigError(n.path, "needs at least one fog class")
        return _frozen(classes)


def _fog_class(n: _Node, name: str, hardware: Mapping[str, HardwareClass]) -> str:
    value = n.text(name)
    if value not in hardware or hardware[value].is_cloud:
        fog = ", ".join(h for h in hardware if not hardware[h].is_cloud)
        raise ConfigError(n.key(name), f"must be a fog hardware class ({fog}), got {value!r}")
    return value


def _time_table(n: _Node, specs: Mapping[str, _TaskSpec], hardware: Mapping[str, HardwareClass]) -> TimeTable:
    with n:
        with n.node("factors") as f:
            p5_f = f.number("p5", gt=0.0, le=1.0)
            p95_f = f.number("p95", ge=1.0)
            step_f = f.number("t_abort", gt=0.0, le=1.0)
        rows: dict[tuple[str, str, SlotType], TimeRow] = {}
        for task in n.names():
            if task == "factors":
                continue
            if task not in specs:
                raise ConfigError(n.key(task), "is not an enabled task type")
            with n.node(task) as t:
                for hw in t.names():
                    if hw not in hardware:
                        raise ConfigError(t.key(hw), "is not a hardware class")
                    with t.node(hw) as h:
                        for q in h.names():
                            if q not in hardware[hw].slot_types:
                                raise ConfigError(h.key(q), f"{hw} has no {q.upper()} slot")
                            slot = cast(SlotType, q)
                            power = hardware[hw].p_dyn_w[slot]
                            rows[(task, hw, slot)] = _time_row(h, q, p5_f, p95_f, step_f, power)
        return TimeTable(rows=_frozen(rows))


def _time_row(h: _Node, q: str, p5_f: float, p95_f: float, step_f: float, slot_w: float) -> TimeRow:
    """A mean alone, or measured values; the placeholder factors fill only what is not measured (Q2). A row's
    dynamic power is its measured energy per run / its mean (12.2), else the slot's power `slot_w`."""
    value = h.raw(q)
    key = h.key(q)
    if not isinstance(value, dict):
        mean = _number(value, key, gt=0.0)
        return TimeRow(mean=mean, p5=p5_f * mean, p95=p95_f * mean, t_abort=step_f * mean, p_dyn_w=slot_w)
    with _Node(value, key) as r:
        mean = r.number("mean", gt=0.0)
        measured_p5 = r.has("p5")
        p5 = r.number("p5", gt=0.0) if measured_p5 else p5_f * mean
        p95 = r.number("p95", gt=0.0) if r.has("p95") else p95_f * mean
        step = r.number("t_abort", gt=0.0) if r.has("t_abort") else step_f * mean
        energy = r.number("energy_j", gt=0.0) if r.has("energy_j") else None
    if not p5 <= mean <= p95:
        raise ConfigError(key, f"needs p5 <= mean <= p95, got {p5}, {mean}, {p95}")
    return TimeRow(
        mean=mean,
        p5=p5,
        p95=p95,
        t_abort=step,
        p_dyn_w=slot_w if energy is None else energy / mean,
        p5_measured=measured_p5,
        energy_measured=energy is not None,
    )


def _t_run_strong(specs: Mapping[str, _TaskSpec], table: TimeTable, strongest: str) -> Mapping[str, float]:
    """system-design 7.1: mean run on the strongest fog class, on its fastest slot type."""
    out: dict[str, float] = {}
    for task in specs:
        if not table.slot_types(task, strongest):
            raise ConfigError(f"time_table_placeholder.{task}.{strongest}", "missing (the strongest class)")
        out[task] = table.fastest(task, strongest)[1].mean
    return _frozen(out)


def _energy(n: _Node, hardware: Mapping[str, HardwareClass]) -> Energy:
    with n:
        n.marker("c_en_max", "computed")  # system-design 12.3: derived
        return Energy(
            pue_fog=n.number("pue_fog", ge=1.0),
            pue_cloud=n.number("pue_cloud", ge=1.0),
            pue_network=n.number("pue_network", ge=1.0),
            e_bh_device=n.number("e_bh_nj_per_bit", ge=0.0) * _J_PER_NJ,
            e_wan_device=n.number("e_wan_nj_per_bit", ge=0.0) * _J_PER_NJ,
            e_down_device=n.number("e_down_nj_per_bit", ge=0.0) * _J_PER_NJ,
            car_tx_w=n.number("car_tx_w", ge=0.0),
            reference_class=_fog_class(n, "reference_class", hardware),
        )


def _stateplane(n: _Node) -> StatePlane:
    with n:
        return StatePlane(
            state_period=n.number("state_period", gt=0.0),
            stale_after=n.number("stale_after", gt=0.0),
            wan_ewma_eta=n.number("wan_ewma_eta", gt=0.0, le=1.0),
            r3=_r3(n.node("r3")),
        )


def _r3(n: _Node) -> R3:
    with n:
        r3 = R3(
            enabled=n.flag("enabled"),
            delta=n.integer("delta", ge=1),
            min_interval=n.number("min_interval", gt=0.0),
            heartbeat=n.number("heartbeat", gt=0.0),
        )
        ratio = r3.heartbeat / r3.min_interval
        if abs(ratio - round(ratio)) > 1e-9:
            raise ConfigError(n.key("heartbeat"), "must be a whole number of min_interval")
        return r3


def _sweep(n: _Node) -> Sweep:
    with n:
        names = ("arrival_rate", "deadline", "input_size", "cars", "fog_capacity", "wan_bandwidth")
        return Sweep(**{k: n.number(k, gt=0.0) for k in names})


def _apply_sweep(cfg: Config) -> Config:
    """16.4 sensitivity (QUESTIONS Q48): the swept quantities scaled after every calibrated value was
    derived at factor 1, so each sweep changes one thing. The fleet factor is applied by the city."""
    sw = cfg.sweep
    if sw.is_default:
        return cfg
    types = {
        name: replace(
            t,
            input_bits=t.input_bits * sw.input_size,
            deadline={m: d * sw.deadline for m, d in t.deadline.items()},
            l_max={m: x * sw.deadline for m, x in t.l_max.items()},
        )
        for name, t in cfg.task_types.items()
    }
    hardware = {
        name: h
        if name == CLOUD
        else replace(
            h,
            c_gpu=max(1, round(h.c_gpu * sw.fog_capacity)) if h.c_gpu else 0,
            c_cpu=max(1, round(h.c_cpu * sw.fog_capacity)) if h.c_cpu else 0,
        )
        for name, h in cfg.hardware.items()
    }
    d = cfg.derived
    derived = replace(
        d,
        b_wan=d.b_wan * sw.wan_bandwidth,
        arrival_rate_per_zone={s: r * sw.arrival_rate for s, r in d.arrival_rate_per_zone.items()},
    )
    return replace(cfg, task_types=types, hardware=hardware, derived=derived)


def _ablation(n: _Node) -> Ablation:
    with n:
        return Ablation(
            neighbours=n.flag("neighbours"),
            predictor=n.flag("predictor"),
            result_forwarding=n.flag("result_forwarding"),
            tof=n.flag("tof"),
            expert=n.text("expert", ("keep", "fade", "clear")),
            online=n.flag("online"),
            federated=n.text("federated", ("none", "fedavg", "finetune")),
        )


def _scheduler(n: _Node) -> Scheduler:
    with n:
        with n.node("probe_timeout") as probe:
            probe_fog, probe_cloud = probe.number("fog", gt=0.0), probe.number("cloud", gt=0.0)
        with n.node("retries") as retries:
            retries_hard, retries_soft = retries.integer("hard"), retries.integer("soft")
        return Scheduler(
            n_res=n.integer("n_res"),
            n_head=n.integer("n_head"),
            t_age=n.number("T_age", gt=0.0),
            probe_timeout_fog=probe_fog,
            probe_timeout_cloud=probe_cloud,
            t_keep=n.number("T_keep", gt=0.0),
            retries_hard=retries_hard,
            retries_soft=retries_soft,
        )


def _timing(n: _Node) -> Timing:
    with n:
        with n.node("m_wd") as m:
            m_fog, m_cloud = m.number("fog", ge=0.0), m.number("cloud", ge=0.0)
        with n.node("quantiles") as qn:
            low, high = qn.number("low", gt=0.0), qn.number("high", gt=0.0)
            if not low < high < 1.0:
                raise ConfigError(qn.path, f"needs 0 < low < high < 1, got {low}, {high}")
        return Timing(
            kappa_up=n.number("kappa_up", gt=0.0),
            m_wd_fog=m_fog,
            m_wd_cloud=m_cloud,
            quantile_low=low,
            quantile_high=high,
            t_ack=n.number("T_ack", gt=0.0),
            t_leave=n.number("T_leave", gt=0.0),
            gps_expiry=n.number("gps_expiry", gt=0.0),
            reward_grace_g=n.number("reward_grace_G", gt=0.0),
            encode=n.number("encode", ge=0.0),
        )


def _tof(n: _Node, hardware: Mapping[str, HardwareClass]) -> Tof:
    with n:
        return Tof(
            alpha=n.number("alpha", gt=0.0),
            alpha_sweep=n.numbers("alpha_sweep", gt=0.0),
            strongest_class=_fog_class(n, "strongest_class", hardware),
        )


def _reward(n: _Node) -> Reward:
    with n:
        return Reward(
            r_ok=n.number("r_ok", gt=0.0),
            c_pen=n.number("C_pen", ge=0.0),
            w3=n.number("w3", ge=0.0),
            c_drop=n.number("C_drop", gt=0.0),
            w=n.number("w", gt=0.0, le=1.0),  # 11.4: w in (0, 1]; STAND-IN until M5 (QUESTIONS Q32)
        )


def _rl(n: _Node) -> Rl:
    with n:
        eps = n.numbers("epsilon_baselines", ge=0.0)
        if len(eps) != 3 or not (eps[0] <= 1.0 and eps[1] <= eps[0] and 0.0 < eps[2] <= 1.0):
            raise ConfigError(
                n.key("epsilon_baselines"),
                f"must be [start, end, fraction] with end <= start <= 1, got {eps}",
            )
        hidden = n.numbers("hidden", gt=0.0)
        if not all(h.is_integer() for h in hidden):
            raise ConfigError(n.key("hidden"), f"must be whole layer widths, got {list(hidden)}")
        with n.node("ppo") as p:
            ppo = Ppo(
                clip=p.number("clip", gt=0.0),
                lr=p.number("lr", gt=0.0),
                gae_lambda=_fraction(p, "gae_lambda"),
                epochs=p.integer("epochs", ge=1),
                minibatch=p.integer("minibatch", ge=1),
                rollout=p.integer("rollout", ge=1),
                vf_coef=p.number("vf_coef", ge=0.0),
                ent_coef=p.number("ent_coef", ge=0.0),
            )
        return Rl(
            gamma_per_tau=n.number("gamma_per_tau", ge=0.0, le=1.0),
            tau=n.number("tau", gt=0.0),
            hidden=tuple(int(h) for h in hidden),
            dueling=n.flag("dueling"),
            double=n.flag("double"),
            optimizer=cast(Literal["adam"], n.text("optimizer", ("adam",))),
            lr=n.number("lr", gt=0.0),
            batch=n.integer("batch", ge=1),
            replay_agent=n.integer("replay_agent", ge=1),
            target_update_every=n.integer("target_update_every", ge=1),
            updates_per_transition=n.number("updates_per_transition", gt=0.0),
            epsilon_online=_fraction(n, "epsilon_online"),
            epsilon_baselines=EpsilonSchedule(start=eps[0], end=eps[1], fraction=eps[2]),
            loss=cast(Literal["mse", "huber"], n.text("loss", ("mse", "huber"))),
            lstm_history_h=n.integer("lstm_history_H", ge=1),
            ppo=ppo,
        )


def _dqfd(n: _Node) -> Dqfd:
    with n:
        with n.node("per") as p:
            per = Per(
                alpha=_fraction(p, "alpha"),
                beta0=_fraction(p, "beta0"),
                beta_final=_fraction(p, "beta_final"),
                eps_demo=p.number("eps_demo", ge=0.0),
                eps_agent=p.number("eps_agent", ge=0.0),
            )
        return Dqfd(
            n_step=n.integer("n_step", ge=1),
            lambda_n=n.number("lambda_n", ge=0.0),
            lambda_margin=n.number("lambda_margin", ge=0.0),
            lambda_l2=n.number("lambda_l2", ge=0.0),
            margin=n.number("margin", ge=0.0),
            per=per,
            pretrain_updates=n.integer("pretrain_updates", ge=1),
            eval_every=n.integer("eval_every", ge=1),
            patience=n.integer("patience", ge=1),
            holdout_share=n.number("holdout_share", gt=0.0, le=0.5),
        )


def _nsga2(n: _Node) -> Nsga2:
    with n:
        n.marker("mutation_per_gene", "inverse_n")  # system-design 13.2: 1 / number of genes
        with n.node("knee_reference") as knee:
            knee_scenarios, knee_seeds = knee.texts("scenarios"), knee.integer("seeds", ge=1)
        return Nsga2(
            population=n.integer("population", ge=2),
            generations=n.integer("generations", ge=1),
            crossover_prob=_fraction(n, "crossover_prob"),
            t_win=n.number("T_win", gt=0.0),
            t_warmup=n.number("T_warmup", ge=0.0),
            windows_per_scenario=n.integer("windows_per_scenario", ge=1),
            expert_filter_margin=n.number("expert_filter_margin", ge=0.0),
            knee_scenarios=knee_scenarios,
            knee_seeds=knee_seeds,
        )


_SEED_RANGE = re.compile(r"^(\d+)-(\d+)$")


def _maps(n: _Node, scenarios: set[str]) -> Mapping[str, MapSpec]:
    out: dict[str, MapSpec] = {}
    with n:
        for name in n.names():
            with n.node(name) as m:
                kind = m.text("kind", MAP_KINDS)
                m.raw("overrides") if m.has("overrides") else None  # merged by pcnme.maps before loading
                if kind == "grid":
                    out[name] = MapSpec(name, kind)
                    continue
                centre = m.numbers("center_lonlat")
                if len(centre) != 2:
                    raise ConfigError(m.key("center_lonlat"), f"must be [lon, lat], got {list(centre)}")
                times: dict[str, float] = {}
                with m.node("time_of_day_s") as t:
                    for k in t.names():
                        times[k] = t.number(k, ge=0.0)
                when: dict[str, str] = {}
                with m.node("scenario_time") as st:
                    for s in st.names():
                        if s not in scenarios:
                            raise ConfigError(st.key(s), "is not a scenario")
                        when[s] = st.text(s, tuple(times))
                missing = scenarios - set(when)
                if missing:
                    raise ConfigError(m.key("scenario_time"), f"misses {sorted(missing)}")
                out[name] = MapSpec(
                    name,
                    kind,
                    source=m.text("source"),
                    center_lonlat=(centre[0], centre[1]),
                    crop_m=m.number("crop_m", gt=0.0),
                    fcd_period_s=m.number("fcd_period_s", gt=0.0),
                    warmup_s=m.number("warmup_s", ge=0.0),
                    trace_s=m.number("trace_s", gt=0.0),
                    time_of_day_s=_frozen(times),
                    scenario_time=_frozen(when),
                )
    return _frozen(out)


def _active_map(root: _Node, maps: Mapping[str, MapSpec]) -> MapSpec:
    name = root.text("map", tuple(maps))
    return maps[name]


def _testbed(n: _Node) -> Testbed:
    with n:
        drain = n.number("drain_s", gt=0.0)
        raw = n.raw("events")
        if not isinstance(raw, list):
            raise ConfigError(n.key("events"), f"must be a list, got {_kind(raw)} {raw!r}")
        events = []
        for i, item in enumerate(raw):
            with _Node(item, n.key(f"events[{i}]")) as e:
                events.append(
                    TestbedEvent(
                        at_s=e.number("at_s", ge=0.0),
                        action=e.text("action", TESTBED_ACTIONS),
                        service=e.text("service"),
                    )
                )
        return Testbed(
            drain_s=drain,
            events=tuple(sorted(events, key=lambda ev: ev.at_s)),
            zone_cpus=n.number("zone_cpus", gt=0.0),
            zone_cpus_learning=n.number("zone_cpus_learning", gt=0.0),
            trainer_sync_s=n.number("trainer_sync_s", gt=0.0),
            preflight_s=n.number("preflight_s", gt=0.0),
            preflight_max_no_ack=n.number("preflight_max_no_ack", ge=0.0, le=1.0),
        )


def _fast_mode(n: _Node) -> FastMode:
    with n:
        split: dict[str, range] = {}
        with n.node("seed_split") as s:
            for purpose in s.names():
                text = s.text(purpose)
                match = _SEED_RANGE.match(text)
                if not match or int(match.group(1)) > int(match.group(2)):
                    raise ConfigError(
                        s.key(purpose), f"must be 'first-last' with first <= last, got {text!r}"
                    )
                seeds = range(int(match.group(1)), int(match.group(2)) + 1)  # both ends included
                for other, taken in split.items():
                    if seeds.start < taken.stop and taken.start < seeds.stop:
                        raise ConfigError(s.key(purpose), f"overlaps {other} (Maus et al.: disjoint ranges)")
                split[purpose] = seeds
        return FastMode(
            episode_length=n.number("episode_length", gt=0.0),
            eval_seeds=n.integer("eval_seeds", ge=1),
            testbed_seeds=n.integer("testbed_seeds", ge=1),
            train_decisions=n.integer("train_decisions", ge=1),
            early_decisions=n.integer("early_decisions", ge=1),
            seed_split=_frozen(split),
        )


def _scenarios(n: _Node, layout: Layout, hardware: Mapping[str, HardwareClass]) -> Mapping[str, Scenario]:
    with n:
        n.marker("arrival_rate", "calibrated")  # system-design 18: lambda_car is derived
        out: dict[str, Scenario] = {}
        for name in n.names():
            if name == "arrival_rate":
                continue
            with n.node(name) as s:
                out[name] = Scenario(
                    name=name,
                    rho_fog=s.number("rho_fog", gt=0.0),
                    deadlines=cast(DeadlineMode, s.text("deadlines", DEADLINE_MODES)),
                    mobility=cast(Mobility, s.text("mobility", ("low", "high"))),
                    fog=_scenario_fog(s, layout, hardware),
                )
        if _WAN_CALIBRATION_SCENARIO not in out:
            raise ConfigError(n.key(_WAN_CALIBRATION_SCENARIO), "missing (B_WAN is set at this scenario, 18)")
        return _frozen(out)


def _scenario_fog(s: _Node, layout: Layout, hardware: Mapping[str, HardwareClass]) -> Mapping[str, str]:
    """`[class]` = that class in every zone; a mapping gives each zone's class."""
    value = s.raw("fog")
    key = s.key("fog")
    if isinstance(value, list):
        if len(value) != 1:
            raise ConfigError(key, "a list must hold one class (every zone); use a mapping zone -> class")
        holder = _Node({"fog": value[0]}, s.path)
        return _frozen(dict.fromkeys(layout.zones, _fog_class(holder, "fog", hardware)))
    with _Node(value, key) as zones:
        classes = {z: _fog_class(zones, z, hardware) for z in layout.zones}
    return _frozen(classes)


def _fedavg(n: _Node) -> FedAvg:
    with n:
        with n.node("T_fl") as t:
            fast = t.number("fast_mode", gt=0.0)
            testbed = t.number("testbed", gt=0.0)
            real_world = t.number("real_world", gt=0.0)
        return FedAvg(
            t_fl_fast_mode=fast,
            t_fl_testbed=testbed,
            t_fl_real_world=real_world,
            upload_deadline=n.number("upload_deadline", gt=0.0),
            finetune_k=n.integer("finetune_K", ge=1),
        )


# --- Derived values (tag C in system-design 18) -------------------------------------------------------------


def _derive(
    layout: Layout,
    types: Mapping[str, TaskType],
    hardware: Mapping[str, HardwareClass],
    table: TimeTable,
    energy: Energy,
    tof: Tof,
    scenarios: Mapping[str, Scenario],
    t_run_strong: Mapping[str, float],
) -> Derived:
    ref = hardware[energy.reference_class]
    if ref.c_gpu == 0:
        raise ConfigError("energy.reference_class", f"{ref.name} has no GPU slot (rho_fog needs one, 16.2)")
    mean_gpu = _mean_gpu_run(types, table, ref.name)
    capacity = ref.c_gpu / mean_gpu
    zones = len(layout.active_zones)

    # system-design 18 (Workload): lambda per zone = rho_fog x c_GPU / mean GPU run; the same mix in every
    # scenario, boulders included, so S4-S6 keep S2's rate (16.2, QUESTIONS Q1).
    per_zone = {s.name: s.rho_fog * capacity for s in scenarios.values()}

    def eligible_bits(mode: DeadlineMode) -> float:
        """Mean cloud-eligible input bits per task: soft tasks and boulders (16.2)."""
        return sum(
            t.share * t.input_bits
            for t in types.values()
            if t.cls == "soft" or _is_boulder(t_run_strong[t.name], tof.alpha, t.deadline[mode])
        )

    # system-design 18 (Links): cloud-eligible bits/s at S2 / 0.9. The 0.9 is S2's rho_fog: one B_WAN gives
    # TI_WAN = rho_fog in S1-S3 (16.2).
    cal = scenarios[_WAN_CALIBRATION_SCENARIO]
    b_wan = per_zone[cal.name] * zones * eligible_bits(cal.deadlines) / cal.rho_fog
    ti_wan = {
        s.name: per_zone[s.name] * zones * eligible_bits(s.deadlines) / b_wan for s in scenarios.values()
    }

    e_ref = {name: _e_ref(t, table, ref, energy) for name, t in types.items()}
    return Derived(
        mean_gpu_run=mean_gpu,
        zone_capacity=capacity,
        t_run_strong=t_run_strong,
        b_wan=b_wan,
        arrival_rate_per_zone=_frozen(per_zone),
        ti_wan=_frozen(ti_wan),
        e_ref=_frozen(e_ref),
        c_en_max=_c_en_max(types, table, hardware, energy, e_ref),
    )


def _mean_gpu_run(types: Mapping[str, TaskType], table: TimeTable, ref: str) -> float:
    """system-design 16.2: the mix's mean GPU run on the reference class (F-GPU)."""
    total = 0.0
    for name, t in types.items():
        row = table.row(name, ref, "gpu")
        if row is None:
            raise ConfigError(
                f"time_table_placeholder.{name}.{ref}.gpu", "missing (needed for rho_fog, 16.2)"
            )
        total += t.share * row.mean
    return total


def _e_ret(task: TaskType, executor: HardwareClass, energy: Energy) -> float:
    """system-design 12.2 (Return): fog executor -> broker -> serving zone = 2 backhaul crossings; cloud ->
    broker = 1 WAN + 1 backhaul; then the radio downlink. One delivery, no republish."""
    network = energy.e_wan + energy.e_bh if executor.is_cloud else 2 * energy.e_bh
    return (network + energy.e_down) * task.result_bits


def _e_ref(task: TaskType, table: TimeTable, ref: HardwareClass, energy: Energy) -> float:
    """system-design 12.3: PUE_fog x P̄ x T on the reference class's fastest slot type + E_ret here.

    P̄ = dynamic energy per run / run time (the row's p_dyn_w; the slot's power for a placeholder row, 18).
    """
    _, row = table.fastest(task.name, ref.name)
    return energy.pue_fog * row.p_dyn_w * row.mean + _e_ret(task, ref, energy)


def _c_en_max(
    types: Mapping[str, TaskType],
    table: TimeTable,
    hardware: Mapping[str, HardwareClass],
    energy: Energy,
    e_ref: Mapping[str, float],
) -> float:
    """system-design 12.3: the largest E_k / E_ref over every task type and option, with p95 run times.

    Options: every fog class as here or a neighbour, and the cloud, on every slot type with a row.
    """
    worst = 0.0
    for name, t in types.items():
        for hw in hardware.values():
            # 12.2 (Forwarding): a neighbour pays e_bh x S, more than here (0), so it is the fog worst case.
            fwd = (energy.e_bh + energy.e_wan) * t.input_bits if hw.is_cloud else energy.e_bh * t.input_bits
            for q in table.slot_types(name, hw.name):
                row = table.rows[(name, hw.name, q)]
                e_k = fwd + energy.pue(hw) * row.p_dyn_w * row.p95 + _e_ret(t, hw, energy)
                worst = max(worst, e_k / e_ref[name])
    return worst
