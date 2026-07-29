"""Configuration loading and validation.

A single ``Config`` object is threaded through the whole pipeline so that no
module ever hard-codes a path, a date or a parameter.

Usage
-----
>>> from mgbsed.config import load_config
>>> cfg = load_config("config/magdalena.yaml")
>>> cfg.period.start
Timestamp('2016-01-01 00:00:00')
>>> cfg.path("data/interim") / "unit_catchments.gpkg"
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

# Repository root = two levels above this file (src/mgbsed/config.py)
REPO_ROOT = Path(__file__).resolve().parents[2]


class ConfigError(ValueError):
    """Raised when the YAML configuration is internally inconsistent."""


# ---------------------------------------------------------------------------
# small typed views over the YAML tree
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Period:
    warmup_start: pd.Timestamp
    start: pd.Timestamp
    end: pd.Timestamp
    dt_hydrology_s: int
    dt_routing_s: int
    dt_sediment_s: int

    @property
    def n_days(self) -> int:
        return int((self.end - self.start).days) + 1

    @property
    def n_warmup_days(self) -> int:
        return int((self.start - self.warmup_start).days)

    def date_index(self, include_warmup: bool = False) -> pd.DatetimeIndex:
        start = self.warmup_start if include_warmup else self.start
        return pd.date_range(start, self.end, freq="D")


@dataclass(frozen=True)
class Station:
    code: str
    name: str
    river: str
    role: str
    has_ssc: bool
    lon: float
    lat: float

    @property
    def is_calibration(self) -> bool:
        return self.role == "calibration"


@dataclass(frozen=True)
class Event:
    key: str
    label: str
    start: pd.Timestamp
    end: pd.Timestamp
    kind: str
    mass_movement: bool = False

    def slice(self) -> slice:
        return slice(self.start, self.end)

    @property
    def n_days(self) -> int:
        return int((self.end - self.start).days) + 1


@dataclass
class Config:
    """Parsed configuration. ``raw`` keeps the untouched YAML tree."""

    raw: dict[str, Any]
    config_path: Path
    period: Period
    stations: list[Station]
    events: list[Event]
    hru_params: dict[str, Any] = field(default_factory=dict)

    # -- generic access ----------------------------------------------------

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Fetch a nested value by dotted path, e.g. ``cfg.get('musle.alpha')``."""
        node: Any = self.raw
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def path(self, *parts: str | Path) -> Path:
        """Resolve a repo-relative path, creating parent directories on demand."""
        p = REPO_ROOT.joinpath(*[str(x) for x in parts])
        return p

    def ensure_dir(self, *parts: str | Path) -> Path:
        p = self.path(*parts)
        p.mkdir(parents=True, exist_ok=True)
        return p

    # -- convenience -------------------------------------------------------

    @property
    def name(self) -> str:
        return str(self.get("project.name", "run"))

    @property
    def seed(self) -> int:
        return int(self.get("project.random_seed", 42))

    @property
    def crs_projected(self) -> str:
        return str(self.get("project.crs_projected", "EPSG:3116"))

    @property
    def crs_geographic(self) -> str:
        return str(self.get("project.crs_geographic", "EPSG:4326"))

    def station(self, code_or_name: str) -> Station:
        for st in self.stations:
            if code_or_name in (st.code, st.name):
                return st
        raise KeyError(f"unknown station: {code_or_name!r}")

    def calibration_stations(self) -> list[Station]:
        return [s for s in self.stations if s.is_calibration]

    def ssc_stations(self) -> list[Station]:
        return [s for s in self.stations if s.has_ssc]

    def event(self, key: str) -> Event:
        for ev in self.events:
            if ev.key == key:
                return ev
        raise KeyError(f"unknown event: {key!r}")

    def flood_events(self) -> list[Event]:
        return [e for e in self.events if e.kind == "flood"]

    @property
    def run_dir(self) -> Path:
        return self.ensure_dir(self.get("output.dir", "outputs/runs"), self.name)

    def copy(self) -> Config:
        """Deep copy -- useful when a calibrator perturbs parameters."""
        return parse_config(copy.deepcopy(self.raw), self.config_path,
                            copy.deepcopy(self.hru_params))


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------


def _ts(value: Any, label: str) -> pd.Timestamp:
    if value is None:
        raise ConfigError(f"missing date: {label}")
    if isinstance(value, pd.Timestamp):
        return value
    if isinstance(value, datetime):
        return pd.Timestamp(value)
    try:
        return pd.Timestamp(str(value))
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"cannot parse date for {label}: {value!r}") from exc


def parse_config(
    raw: dict[str, Any],
    config_path: Path,
    hru_params: dict[str, Any] | None = None,
) -> Config:
    """Turn a raw YAML tree into a validated :class:`Config`."""
    if "period" not in raw:
        raise ConfigError("configuration has no 'period' block")

    p = raw["period"]
    period = Period(
        warmup_start=_ts(p.get("warmup_start", p.get("start")), "period.warmup_start"),
        start=_ts(p.get("start"), "period.start"),
        end=_ts(p.get("end"), "period.end"),
        dt_hydrology_s=int(p.get("dt_hydrology_s", 86400)),
        dt_routing_s=int(p.get("dt_routing_s", 180)),
        dt_sediment_s=int(p.get("dt_sediment_s", p.get("dt_routing_s", 180))),
    )

    if period.end <= period.start:
        raise ConfigError("period.end must be after period.start")
    if period.warmup_start > period.start:
        raise ConfigError("period.warmup_start must be on or before period.start")
    if period.dt_hydrology_s % period.dt_routing_s != 0:
        raise ConfigError(
            "dt_hydrology_s must be an integer multiple of dt_routing_s "
            f"(got {period.dt_hydrology_s} and {period.dt_routing_s})"
        )

    stations = [
        Station(
            code=str(s["code"]),
            name=str(s["name"]),
            river=str(s.get("river", "unknown")),
            role=str(s.get("role", "validation")),
            has_ssc=bool(s.get("has_ssc", False)),
            lon=float(s["lon"]),
            lat=float(s["lat"]),
        )
        for s in raw.get("stations", [])
    ]
    codes = [s.code for s in stations]
    if len(codes) != len(set(codes)):
        dupes = {c for c in codes if codes.count(c) > 1}
        raise ConfigError(f"duplicate station codes: {sorted(dupes)}")

    events: list[Event] = []
    for e in raw.get("events", []):
        ev = Event(
            key=str(e["key"]),
            label=str(e.get("label", e["key"])),
            start=_ts(e["start"], f"events.{e['key']}.start"),
            end=_ts(e["end"], f"events.{e['key']}.end"),
            kind=str(e.get("kind", "flood")),
            mass_movement=bool(e.get("mass_movement", False)),
        )
        if ev.end < ev.start:
            raise ConfigError(f"event {ev.key}: end before start")
        # An event outside the simulated window would silently produce empty
        # tables later on -- fail loudly instead.
        if ev.start < period.warmup_start or ev.end > period.end:
            raise ConfigError(
                f"event {ev.key} ({ev.start.date()}..{ev.end.date()}) falls outside "
                f"the simulated period ({period.warmup_start.date()}..{period.end.date()})"
            )
        events.append(ev)

    return Config(
        raw=raw,
        config_path=config_path,
        period=period,
        stations=stations,
        events=events,
        hru_params=hru_params or {},
    )


def load_config(
    path: str | Path = "config/magdalena.yaml",
    hru_path: str | Path | None = None,
) -> Config:
    """Load the main config plus (optionally) the HRU parameter file.

    If ``hru_path`` is omitted, a sibling file named
    ``hru_params_<basin>.calibrated.yaml`` is preferred over
    ``hru_params_<basin>.yaml`` so that calibrated runs pick up new parameters
    automatically.
    """
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    if not cfg_path.exists():
        raise FileNotFoundError(f"config not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    hru: dict[str, Any] = {}
    if hru_path is None:
        stem = cfg_path.stem  # e.g. "magdalena"
        candidates = [
            cfg_path.parent / f"hru_params_{stem}.calibrated.yaml",
            cfg_path.parent / f"hru_params_{stem}.yaml",
        ]
        hru_file = next((c for c in candidates if c.exists()), None)
    else:
        hru_file = Path(hru_path)
        if not hru_file.is_absolute():
            hru_file = REPO_ROOT / hru_file
        if not hru_file.exists():
            raise FileNotFoundError(f"HRU parameter file not found: {hru_file}")

    if hru_file is not None:
        with hru_file.open("r", encoding="utf-8") as fh:
            hru = yaml.safe_load(fh) or {}
        n_declared = int(hru.get("meta", {}).get("n_hru", 0) or 0)
        n_found = len(hru.get("hrus", []))
        if n_declared and n_declared != n_found:
            raise ConfigError(
                f"{hru_file.name}: meta.n_hru={n_declared} but {n_found} HRUs defined"
            )

    return parse_config(raw, cfg_path, hru)


def dump_config(cfg: Config, dest: str | Path) -> Path:
    """Write the effective configuration next to a run -- provenance matters."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.raw, fh, sort_keys=False, allow_unicode=True)
    return dest
