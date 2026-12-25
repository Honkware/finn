#!/usr/bin/env python3
"""Asynchronous worker-pool SPSA tuner for Finn CPU (AbOnly) and Hybrid (AbPrimary) search."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class ParamSpec:
    name: str
    init: float
    lo: float
    hi: float
    c0: float
    r_end: float
    is_int: bool
    env_group: str

    def c_min(self) -> float:
        floor = 0.25 * self.c0
        return max(1.0, floor) if self.is_int else max(1e-6, floor)


CPU_CORE_TUNE_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("rfp_d", 72.0, 35.0, 130.0, 8.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("rfp_imp", 52.0, 10.0, 100.0, 8.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("rfp_ow", 18.0, 0.0, 60.0, 6.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("razor_d", 220.0, 100.0, 400.0, 24.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("nmp_div", 200.0, 100.0, 360.0, 20.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("probcut_m", 200.0, 100.0, 360.0, 20.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_base_100", 80.0, 40.0, 140.0, 10.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_div_100", 235.0, 160.0, 320.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_hist_div", 16000.0, 4000.0, 32000.0, 1800.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_cut", 1024.0, 256.0, 3072.0, 200.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_noimp", 1024.0, 128.0, 2048.0, 180.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("fp_base", 115.0, 40.0, 260.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("fp_d", 85.0, 35.0, 160.0, 12.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("hist_prune_m", 2800.0, 800.0, 5000.0, 350.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("see_quiet_m", 25.0, 5.0, 60.0, 4.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("see_cap_m", 95.0, 35.0, 170.0, 12.0, 0.015, True, "FINN_TUNE_PARAMS"),
)

SMALL_NNUE_SPEC = ParamSpec("small_thresh", 960.0, 200.0, 1800.0, 120.0, 0.015, True, "FINN_TUNE_PARAMS")

CPU_EXTENDED_TUNE_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("nmp_near_miss", 60.0, 0.0, 200.0, 12.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_fds_thresh", 3072.0, 1024.0, 6144.0, 320.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_deeper", 35.0, 10.0, 120.0, 8.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("lmr_ttpv", 1024.0, 256.0, 2048.0, 160.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("hist_bonus_slope", 240.0, 100.0, 420.0, 24.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("qs_see_base", 0.0, -150.0, 100.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("se_margin_mult", 150.0, 80.0, 300.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("opt_scale", 120.0, 0.0, 250.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("corr_w_pawn", 128.0, 0.0, 512.0, 24.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("corr_w_np_stm", 96.0, 0.0, 512.0, 20.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("corr_w_np_ntm", 96.0, 0.0, 512.0, 20.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("corr_w_major", 80.0, 0.0, 512.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("corr_w_minor", 80.0, 0.0, 512.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("corr_w_cont1", 80.0, 0.0, 512.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
    ParamSpec("corr_w_cont2", 80.0, 0.0, 512.0, 18.0, 0.015, True, "FINN_TUNE_PARAMS"),
)

TM_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("tm_horizon_base", 24.0, 14.0, 40.0, 2.0, 0.015, False, "FINN_TM_PARAMS"),
    ParamSpec("tm_horizon_slope", 0.30, 0.0, 1.20, 0.08, 0.015, False, "FINN_TM_PARAMS"),
    ParamSpec("tm_inc_frac", 0.80, 0.30, 1.00, 0.06, 0.015, False, "FINN_TM_PARAMS"),
    ParamSpec("tm_node_base", 1.21, 0.80, 1.80, 0.08, 0.015, False, "FINN_TM_PARAMS"),
    ParamSpec("tm_node_scale", 1.80, 0.50, 3.50, 0.20, 0.015, False, "FINN_TM_PARAMS"),
    ParamSpec("tm_fall_gain", 11.0, 2.0, 30.0, 2.0, 0.015, False, "FINN_TM_PARAMS"),
    ParamSpec("tm_instab_gain", 0.50, 0.10, 1.50, 0.10, 0.015, False, "FINN_TM_PARAMS"),
    ParamSpec("tm_max_mult", 2.15, 1.20, 3.50, 0.18, 0.015, False, "FINN_TM_PARAMS"),
)

HYBRID_ORACLE_SPECS: tuple[ParamSpec, ...] = (
    ParamSpec("min_depth", 3.0, 2.0, 24.0, 1.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("max_probe_ply", 16.0, 1.0, 64.0, 2.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("max_enqueue_ply", 14.0, 1.0, 64.0, 2.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("val_mg_pct", 55.0, 0.0, 75.0, 6.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("val_eg_pct", 40.0, 0.0, 50.0, 5.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("val_clamp_cp", 360.0, 0.0, 550.0, 35.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("policy_lmr_scale", 280.0, 0.0, 600.0, 30.0, 0.015, False, "FINN_ORACLE_CFG"),
    ParamSpec("policy_order_scale", 40000.0, 0.0, 100000.0, 4500.0, 0.015, False, "FINN_ORACLE_CFG"),
    ParamSpec("prop_quiet_num", 7.0, 0.0, 8.0, 1.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("prop_tac_num", 5.0, 0.0, 8.0, 1.0, 0.015, True, "FINN_ORACLE_CFG"),
    ParamSpec("prefetch_max_ply", 6.0, 0.0, 16.0, 1.5, 0.015, True, "FINN_ORACLE_CFG"),
)


@dataclass
class ScheduleParams:
    total_pairs: int
    stability_a: float
    alpha: float = 0.602
    gamma: float = 0.101
    r_end_override: float | None = None

    def step_coeffs(self, spec: ParamSpec, k: int) -> tuple[float, float, float]:
        # OpenBench SPSA schedule: c_k >= c_min, a_k = a_0 / (k + A)^alpha, r_k = a_k / c_k.
        n = max(1, self.total_pairs)
        kk = max(1, k)
        c_min = spec.c_min()
        c_end = max(c_min, spec.c0 / (n ** self.gamma))
        r_end = self.r_end_override if self.r_end_override is not None else spec.r_end
        a_end = r_end * (c_end * c_end)
        a0 = a_end * ((self.stability_a + n) ** self.alpha)
        c_k = max(c_min, spec.c0 / (kk ** self.gamma))
        a_k = a0 / ((kk + self.stability_a) ** self.alpha)
        r_k = a_k / c_k
        return c_k, a_k, r_k


@dataclass
class PairSample:
    pair_id: int
    step_k: int
    opening: str
    delta: list[float]
    c_k: list[float]
    a_k: list[float]
    r_k: list[float]
    plus_vals: list[float]
    minus_vals: list[float]
    plus_env: dict[str, str]
    minus_env: dict[str, str]


@dataclass
class PairOutcome:
    sample: PairSample
    diff: int  # Pentanomial score diff in {-2, -1, 0, +1, +2}
    games: int


def stochastic_round(value: float, rng: random.Random) -> int:
    lo = math.floor(value)
    frac = value - lo
    if frac <= 0.0:
        return lo
    return lo + (1 if rng.random() < frac else 0)


def clamp_float(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else (hi if value > hi else value)


def format_env_groups(
    specs: list[ParamSpec],
    values: list[float],
    base_envs: dict[str, str] | None = None,
) -> dict[str, str]:
    groups: dict[str, list[str]] = {}
    if base_envs:
        for group, raw in base_envs.items():
            if raw.strip():
                groups[group] = [tok.strip() for tok in raw.split(",") if tok.strip()]

    tuned_keys_by_group: dict[str, set[str]] = {}
    for spec in specs:
        tuned_keys_by_group.setdefault(spec.env_group, set()).add(spec.name)

    for group, keys in tuned_keys_by_group.items():
        if group in groups:
            groups[group] = [
                tok for tok in groups[group]
                if tok.split("=", 1)[0].strip() not in keys
            ]
        else:
            groups[group] = []

    for spec, val in zip(specs, values):
        if spec.is_int:
            rendered = str(int(round(val)))
        else:
            rendered = f"{val:.3f}".rstrip("0").rstrip(".")
            if rendered == "-0":
                rendered = "0"
        groups.setdefault(spec.env_group, []).append(f"{spec.name}={rendered}")

    return {g: ",".join(items) for g, items in groups.items() if items}


def parse_pentanomial_pair(pgn_text: str, plus_name: str) -> tuple[int, int]:
    """Parse one reversed-color pair from PGN into (diff in {-2..+2}, valid_games)."""
    half_pts = 0
    games = 0
    for blk in re.split(r'(?=\[Event ")', pgn_text.strip()):
        m_white = re.search(r'\[White "([^"]+)"\]', blk)
        m_res = re.search(r'\[Result "([^"]+)"\]', blk)
        if not (m_white and m_res):
            continue
        res = m_res.group(1)
        if res not in ("1-0", "0-1", "1/2-1/2"):
            continue
        games += 1
        plus_white = m_white.group(1) == plus_name
        if res == "1/2-1/2":
            half_pts += 1
        elif (res == "1-0" and plus_white) or (res == "0-1" and not plus_white):
            half_pts += 2
    if games != 2:
        return 0, games
    return half_pts - 2, games


def pentanomial_stats(penta: list[int]) -> tuple[float, float, float]:
    """Return (elo, ci95, score_pct) from [LL, LD, WL/DD, WD, WW] counts."""
    n = sum(penta)
    if n <= 0:
        return 0.0, 0.0, 50.0
    xs = (0.0, 0.25, 0.5, 0.75, 1.0)
    mu = sum(c * x for c, x in zip(penta, xs)) / n
    var = sum(c * ((x - mu) ** 2) for c, x in zip(penta, xs)) / n
    se = math.sqrt(var / n) if n > 1 else 0.0
    mu_c = clamp_float(mu, 1e-4, 1.0 - 1e-4)
    elo = -400.0 * math.log10(1.0 / mu_c - 1.0)
    lo_c = clamp_float(mu - 1.959964 * se, 1e-4, 1.0 - 1e-4)
    hi_c = clamp_float(mu + 1.959964 * se, 1e-4, 1.0 - 1e-4)
    elo_lo = -400.0 * math.log10(1.0 / lo_c - 1.0)
    elo_hi = -400.0 * math.log10(1.0 / hi_c - 1.0)
    return elo, 0.5 * (elo_hi - elo_lo), 100.0 * mu


def _serialize_rng_state(state: tuple) -> list:
    version, internal, gauss_next = state
    return [version, list(internal), gauss_next]


def _deserialize_rng_state(raw: list) -> tuple:
    version, internal, gauss_next = raw
    return (int(version), tuple(int(x) for x in internal), gauss_next)


def build_specs(
    mode: str,
    param_set: str,
    has_small_nnue: bool,
    params_json: Path | None,
    include_tm: bool,
) -> list[ParamSpec]:
    if params_json is not None:
        raw = json.loads(params_json.read_text(encoding="utf-8"))
        specs: list[ParamSpec] = []
        for item in raw:
            specs.append(
                ParamSpec(
                    name=str(item["name"]),
                    init=float(item["init"]),
                    lo=float(item["lo"]),
                    hi=float(item["hi"]),
                    c0=float(item["c0"]),
                    r_end=float(item.get("r_end", 0.015)),
                    is_int=bool(item.get("is_int", True)),
                    env_group=str(item.get("env_group", "FINN_TUNE_PARAMS")),
                )
            )
        if not specs:
            raise ValueError(f"empty parameter list in {params_json}")
        return specs

    if mode == "hybrid":
        out = list(HYBRID_ORACLE_SPECS)
        if include_tm:
            out.extend(TM_SPECS)
        return out

    out = list(CPU_CORE_TUNE_SPECS)
    if has_small_nnue:
        out.append(SMALL_NNUE_SPEC)
    if param_set == "extended":
        out.extend(CPU_EXTENDED_TUNE_SPECS)
    if include_tm:
        out.extend(TM_SPECS)
    return out


def apply_init_overrides(specs: list[ParamSpec], env_map: dict[str, str]) -> list[float]:
    parsed: dict[str, float] = {}
    for raw in env_map.values():
        for tok in raw.split(","):
            if "=" in tok:
                k, v = tok.split("=", 1)
                parsed[k.strip()] = float(v.strip())
    return [clamp_float(parsed.get(s.name, s.init), s.lo, s.hi) for s in specs]


class SpsaCoordinator:
    def __init__(
        self,
        specs: list[ParamSpec],
        schedule: ScheduleParams,
        openings: list[str],
        mode: str,
        batch_pairs: int,
        seed: int,
        out_json: Path,
        base_envs: dict[str, str],
        init_theta: list[float] | None = None,
        log_every: int = 1,
    ) -> None:
        self.specs = specs
        self.schedule = schedule
        self.openings = openings if openings else ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"]
        self.mode = mode
        self.batch_pairs = max(1, batch_pairs)
        self.out_json = out_json
        self.base_envs = dict(base_envs)
        self.log_every = max(1, log_every)

        self.init_theta = list(init_theta) if init_theta is not None else [s.init for s in specs]
        self.theta = list(self.init_theta)
        self.rng = random.Random(seed)
        self.seed = seed

        self.dispatched_pairs = 0
        self.completed_pairs = 0
        self.updates = 0
        self.failed_pairs = 0
        self.opening_cursor = 0
        self.penta = [0, 0, 0, 0, 0]
        self.pending: list[PairOutcome] = []
        self.start_wall = time.perf_counter()
        self.prev_wall_s = 0.0
        self.lock = threading.Lock()
        self.io_lock = threading.Lock()
        self._last_written_update = -1

    def load_checkpoint(self, path: Path) -> None:
        data = json.loads(path.read_text(encoding="utf-8"))
        saved_names = data.get("param_names", [])
        cur_names = [s.name for s in self.specs]
        if saved_names != cur_names:
            raise ValueError(
                f"checkpoint parameter mismatch: expected {cur_names}, found {saved_names}"
            )
        self.theta = [float(v) for v in data["theta"]]
        self.init_theta = [float(v) for v in data.get("init_theta", self.init_theta)]
        self.completed_pairs = int(data["completed_pairs"])
        self.dispatched_pairs = self.completed_pairs
        self.updates = int(data["updates"])
        self._last_written_update = self.updates
        self.failed_pairs = int(data.get("failed_pairs", 0))
        self.opening_cursor = int(data.get("opening_cursor", self.completed_pairs))
        self.penta = [int(x) for x in data["penta"]]
        self.prev_wall_s = float(data.get("wall_s", 0.0))
        if "rng_state" in data:
            self.rng.setstate(_deserialize_rng_state(data["rng_state"]))

    def drift_metrics(self) -> tuple[float, float]:
        norms = [
            abs(self.theta[i] - self.init_theta[i]) / max(1e-6, self.specs[i].c0)
            for i in range(len(self.specs))
        ]
        l2 = math.sqrt(sum(x * x for x in norms) / max(1, len(norms)))
        return l2, max(norms) if norms else 0.0

    def next_sample(self) -> PairSample | None:
        with self.lock:
            if self.dispatched_pairs >= self.schedule.total_pairs:
                return None
            self.dispatched_pairs += 1
            pair_id = self.dispatched_pairs
            step_k = max(1, self.completed_pairs + 1)

            opening = self.openings[self.opening_cursor % len(self.openings)]
            self.opening_cursor += 1

            delta: list[float] = []
            c_k_list: list[float] = []
            a_k_list: list[float] = []
            r_k_list: list[float] = []
            plus_vals: list[float] = []
            minus_vals: list[float] = []

            for i, spec in enumerate(self.specs):
                c_k, a_k, r_k = self.schedule.step_coeffs(spec, step_k)
                d_i = 1.0 if self.rng.random() < 0.5 else -1.0
                raw_p = clamp_float(self.theta[i] + d_i * c_k, spec.lo, spec.hi)
                raw_m = clamp_float(self.theta[i] - d_i * c_k, spec.lo, spec.hi)
                if spec.is_int:
                    lo_i = math.ceil(spec.lo)
                    hi_i = math.floor(spec.hi)
                    val_p = float(max(lo_i, min(hi_i, stochastic_round(raw_p, self.rng))))
                    val_m = float(max(lo_i, min(hi_i, stochastic_round(raw_m, self.rng))))
                else:
                    val_p = raw_p
                    val_m = raw_m
                delta.append(d_i)
                c_k_list.append(c_k)
                a_k_list.append(a_k)
                r_k_list.append(r_k)
                plus_vals.append(val_p)
                minus_vals.append(val_m)

            plus_env = format_env_groups(self.specs, plus_vals, self.base_envs)
            minus_env = format_env_groups(self.specs, minus_vals, self.base_envs)
            return PairSample(
                pair_id=pair_id,
                step_k=step_k,
                opening=opening,
                delta=delta,
                c_k=c_k_list,
                a_k=a_k_list,
                r_k=r_k_list,
                plus_vals=plus_vals,
                minus_vals=minus_vals,
                plus_env=plus_env,
                minus_env=minus_env,
            )

    def _apply_batch_locked(self) -> tuple[dict | None, str | None]:
        if not self.pending:
            return None, None
        batch = self.pending
        self.pending = []
        self.updates += 1
        k_now = max(1, self.completed_pairs)

        for i, spec in enumerate(self.specs):
            c_now, _, _ = self.schedule.step_coeffs(spec, k_now)
            raw_step = 0.0
            for outcome in batch:
                raw_step += outcome.sample.r_k[i] * (outcome.diff * 0.5) * outcome.sample.delta[i]
            max_step = 2.0 * c_now
            clipped = clamp_float(raw_step, -max_step, max_step)
            self.theta[i] = clamp_float(self.theta[i] + clipped, spec.lo, spec.hi)

        payload = self._build_payload_locked()
        log_line = None
        if self.updates % self.log_every == 0 or self.completed_pairs >= self.schedule.total_pairs:
            elapsed = self.prev_wall_s + (time.perf_counter() - self.start_wall)
            rate = self.completed_pairs / max(1e-6, elapsed)
            rem_s = max(0.0, (self.schedule.total_pairs - self.completed_pairs) / max(1e-6, rate))
            elo, ci95, _ = pentanomial_stats(self.penta)
            drift_l2, drift_max = self.drift_metrics()
            log_line = (
                f"[SPSA {self.mode} u={self.updates:04d} pairs={self.completed_pairs}/{self.schedule.total_pairs}] "
                f"penta={self.penta} elo={elo:+.1f}+/-{ci95:.1f} "
                f"drift_l2={drift_l2:.3f} drift_max={drift_max:.3f} "
                f"rate={rate:.2f}p/s eta={rem_s:.0f}s"
            )
        return payload, log_line

    def _build_payload_locked(self) -> dict:
        wall_s = round(self.prev_wall_s + (time.perf_counter() - self.start_wall), 2)
        elo, ci95, score_pct = pentanomial_stats(self.penta)
        drift_l2, drift_max = self.drift_metrics()
        env_by_group = format_env_groups(self.specs, self.theta, self.base_envs)
        rounded_params = {
            s.name: (int(round(self.theta[i])) if s.is_int else round(self.theta[i], 4))
            for i, s in enumerate(self.specs)
        }
        return {
            "version": 1,
            "mode": self.mode,
            "completed_pairs": self.completed_pairs,
            "total_pairs": self.schedule.total_pairs,
            "updates": self.updates,
            "failed_pairs": self.failed_pairs,
            "batch_pairs": self.batch_pairs,
            "schedule": {
                "A": self.schedule.stability_a,
                "alpha": self.schedule.alpha,
                "gamma": self.schedule.gamma,
                "r_end_override": self.schedule.r_end_override,
            },
            "penta": list(self.penta),
            "elo_est": round(elo, 2),
            "elo_ci95": round(ci95, 2),
            "score_pct": round(score_pct, 2),
            "drift_l2": round(drift_l2, 4),
            "drift_max_norm": round(drift_max, 4),
            "wall_s": wall_s,
            "opening_cursor": self.opening_cursor,
            "param_names": [s.name for s in self.specs],
            "init_theta": list(self.init_theta),
            "theta": list(self.theta),
            "params": rounded_params,
            "env_by_group": env_by_group,
            "rng_state": _serialize_rng_state(self.rng.getstate()),
        }

    def _write_checkpoint(self, payload: dict) -> None:
        update_id = int(payload.get("updates", 0))
        with self.io_lock:
            if update_id < self._last_written_update:
                return
            self.out_json.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.out_json.with_suffix(
                f"{self.out_json.suffix}.tmp.{os.getpid()}.{threading.get_ident()}"
            )
            tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, self.out_json)
            self._last_written_update = update_id

    def submit_outcome(self, outcome: PairOutcome, quiet: bool = False) -> None:
        payload = None
        log_line = None
        with self.lock:
            if outcome.games != 2:
                self.failed_pairs += 1
            else:
                self.completed_pairs += 1
                self.penta[outcome.diff + 2] += 1
                self.pending.append(outcome)
                if len(self.pending) >= self.batch_pairs:
                    payload, log_line = self._apply_batch_locked()
        if payload is not None:
            self._write_checkpoint(payload)
        if log_line is not None and not quiet:
            print(log_line, flush=True)

    def flush_and_finalize(self, quiet: bool = False) -> dict:
        with self.lock:
            payload, log_line = self._apply_batch_locked()
            if payload is None:
                payload = self._build_payload_locked()
        self._write_checkpoint(payload)
        if log_line is not None and not quiet:
            print(log_line, flush=True)
        return payload


class FastchessPairEvaluator:
    def __init__(
        self,
        finn_bin: Path,
        fastchess_bin: Path,
        nnue: Path,
        small_nnue: Path | None,
        weights: Path | None,
        syzygy: Path | None,
        mode: str,
        tc: str,
        threads: int,
        hash_mb: int,
        move_overhead: int,
        gpus: list[int],
        scratch_root: Path,
    ) -> None:
        self.finn_bin = finn_bin
        self.fastchess_bin = fastchess_bin
        self.nnue = nnue
        self.small_nnue = small_nnue
        self.weights = weights
        self.syzygy = syzygy
        self.mode = mode
        self.tc = tc
        self.threads = threads
        self.hash_mb = hash_mb
        self.move_overhead = move_overhead
        self.gpus = gpus
        self.scratch_root = scratch_root

    def _write_wrapper(
        self,
        path: Path,
        env_vars: dict[str, str],
        gpu_id: int | None,
    ) -> None:
        lines = ["#!/usr/bin/env bash", "set -euo pipefail"]
        if gpu_id is not None:
            lines.append(f"export CUDA_VISIBLE_DEVICES={shlex.quote(str(gpu_id))}")
        for key in sorted(env_vars):
            lines.append(f"export {key}={shlex.quote(env_vars[key])}")
        lines.append(f"exec {shlex.quote(str(self.finn_bin))} \"$@\"")
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.chmod(stat.S_IRWXU | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
        os.replace(tmp, path)

    def __call__(self, worker_id: int, sample: PairSample) -> PairOutcome:
        wdir = self.scratch_root / f"w{worker_id}"
        wdir.mkdir(parents=True, exist_ok=True)
        gpu_id = self.gpus[worker_id % len(self.gpus)] if (self.mode == "hybrid" and self.gpus) else None

        w_plus = wdir / "plus.sh"
        w_minus = wdir / "minus.sh"
        epd_file = wdir / "pair.epd"
        pgn_file = wdir / "pair.pgn"

        self._write_wrapper(w_plus, sample.plus_env, gpu_id)
        self._write_wrapper(w_minus, sample.minus_env, gpu_id)
        epd_file.write_text(sample.opening + "\n", encoding="utf-8")
        pgn_file.unlink(missing_ok=True)

        search_mode = "AbPrimary" if self.mode == "hybrid" else "AbOnly"
        common_opts = [
            f"option.SearchMode={search_mode}",
            f"option.Threads={self.threads}",
            f"option.Hash={self.hash_mb}",
            f"option.Move Overhead={self.move_overhead}",
            f"option.NnueFile={self.nnue}",
        ]
        if self.small_nnue is not None and self.small_nnue.is_file():
            common_opts.append(f"option.SmallNnueFile={self.small_nnue}")
        if self.syzygy is not None and self.syzygy.is_dir():
            common_opts.append(f"option.SyzygyPath={self.syzygy}")
        if self.mode == "hybrid":
            if self.weights is not None:
                common_opts.append(f"option.WeightsFile={self.weights}")
            # CUDA_VISIBLE_DEVICES remaps the pinned physical GPU to ordinal 0.
            common_opts.append("option.GPUs=0")

        cmd = [
            str(self.fastchess_bin),
            "-engine",
            f"cmd={w_plus}",
            "name=Plus",
            *common_opts,
            "-engine",
            f"cmd={w_minus}",
            "name=Minus",
            *common_opts,
            "-openings",
            f"file={epd_file}",
            "format=epd",
            "order=sequential",
            "-each",
            f"tc={self.tc}",
            "-rounds",
            "1",
            "-repeat",
            "-concurrency",
            "1",
            "-recover",
            "-draw",
            "movenumber=40",
            "movecount=8",
            "score=10",
            "-resign",
            "movecount=3",
            "score=600",
            "twosided=true",
            "-pgnout",
            f"file={pgn_file}",
        ]
        if self.syzygy is not None and self.syzygy.is_dir():
            cmd.extend(["-tb", str(self.syzygy)])

        subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        pgn_text = pgn_file.read_text(encoding="utf-8", errors="replace") if pgn_file.is_file() else ""
        diff, games = parse_pentanomial_pair(pgn_text, "Plus")
        return PairOutcome(sample=sample, diff=diff, games=games)


class MockQuadraticEvaluator:
    """Synthetic quadratic Elo oracle for --dry-run and --self-test verification."""

    def __init__(
        self,
        specs: list[ParamSpec],
        targets: list[float],
        elo_scale: float = 180.0,
        seed: int = 12345,
        sleep_s: float = 0.0,
    ) -> None:
        self.specs = specs
        self.targets = targets
        self.elo_scale = elo_scale
        self.seed = seed
        self.sleep_s = sleep_s

    def _loss(self, vals: list[float]) -> float:
        total = 0.0
        for val, tgt, spec in zip(vals, self.targets, self.specs):
            span = max(1.0, 0.25 * (spec.hi - spec.lo))
            z = (val - tgt) / span
            total += z * z
        return total / max(1, len(self.specs))

    def __call__(self, worker_id: int, sample: PairSample) -> PairOutcome:
        if self.sleep_s > 0.0:
            time.sleep(self.sleep_s)
        elo_diff = self.elo_scale * (self._loss(sample.minus_vals) - self._loss(sample.plus_vals))
        win_prob = 1.0 / (1.0 + math.pow(10.0, -elo_diff / 400.0))
        # Seed deterministically per pair_id so async worker scheduling never breaks reproducibility.
        pair_rng = random.Random(self.seed + sample.pair_id * 1000003)
        half_pts = 0
        for _ in range(2):
            draw_p = max(0.05, 0.45 * (1.0 - abs(2.0 * win_prob - 1.0)))
            w_p = max(0.0, win_prob - 0.5 * draw_p)
            u = pair_rng.random()
            if u < w_p:
                half_pts += 2
            elif u < w_p + draw_p:
                half_pts += 1
        return PairOutcome(sample=sample, diff=half_pts - 2, games=2)


def run_async_pool(
    coord: SpsaCoordinator,
    evaluator: Callable[[int, PairSample], PairOutcome],
    num_workers: int,
    quiet: bool = False,
) -> dict:
    errors: list[BaseException] = []
    err_lock = threading.Lock()
    stop_event = threading.Event()

    def worker_loop(worker_id: int) -> None:
        while not stop_event.is_set():
            sample = coord.next_sample()
            if sample is None:
                return
            try:
                outcome = evaluator(worker_id, sample)
                coord.submit_outcome(outcome, quiet=quiet)
            except BaseException as exc:
                with err_lock:
                    errors.append(exc)
                stop_event.set()
                return

    workers = [
        threading.Thread(target=worker_loop, args=(wid,), name=f"spsa-w{wid}", daemon=True)
        for wid in range(max(1, num_workers))
    ]
    for w in workers:
        w.start()
    for w in workers:
        w.join()

    if errors:
        raise errors[0]
    return coord.flush_and_finalize(quiet=quiet)


def _oracle_schedule(
    c0: float,
    r_end: float,
    is_int: bool,
    total_pairs: int,
    stability_a: float,
    k: int,
    alpha: float = 0.602,
    gamma: float = 0.101,
) -> tuple[float, float, float]:
    c_min = max(1.0, 0.25 * c0) if is_int else max(1e-6, 0.25 * c0)
    c_end = max(c_min, c0 / (total_pairs ** gamma))
    a0 = (r_end * c_end * c_end) * ((stability_a + total_pairs) ** alpha)
    c_k = max(c_min, c0 / (k ** gamma))
    a_k = a0 / ((k + stability_a) ** alpha)
    return c_k, a_k, a_k / c_k


def run_self_test() -> int:
    # 1. Rademacher symmetry check.
    rng_sym = random.Random(2026)
    n_trials = 20_000
    s_delta = sum(1.0 if rng_sym.random() < 0.5 else -1.0 for _ in range(n_trials))
    mean_delta = s_delta / n_trials
    assert abs(mean_delta) < 0.03, f"Rademacher mean drift too large: {mean_delta}"

    # 2. Stochastic rounding unbiasedness + support check.
    rng_sr = random.Random(42)
    for target in (0.13, 3.75, 10.5, -2.4, 7.0):
        samples = [stochastic_round(target, rng_sr) for _ in range(15_000)]
        lo_exp, hi_exp = math.floor(target), math.ceil(target)
        assert all(v in (lo_exp, hi_exp) for v in samples), f"out-of-support sample for {target}"
        mean_v = sum(samples) / len(samples)
        assert abs(mean_v - target) < 0.025, f"biased stochastic rounding for {target}: {mean_v}"

    # 3. Schedule formula parity + integer c_min floor.
    test_specs = [
        ParamSpec("p_int_small", 3.0, 2.0, 24.0, 1.0, 0.04, True, "FINN_ORACLE_CFG"),
        ParamSpec("p_int_wide", 100.0, 20.0, 200.0, 16.0, 0.04, True, "FINN_TUNE_PARAMS"),
        ParamSpec("p_float", 280.0, 0.0, 600.0, 30.0, 0.04, False, "FINN_ORACLE_CFG"),
    ]
    sched = ScheduleParams(total_pairs=2000, stability_a=200.0)
    for spec in test_specs:
        for k in (1, 10, 500, 2000):
            got = sched.step_coeffs(spec, k)
            exp = _oracle_schedule(spec.c0, spec.r_end, spec.is_int, 2000, 200.0, k)
            assert all(math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(got, exp))
            assert got[0] >= spec.c_min()
            if spec.is_int:
                assert got[0] >= 1.0

    # 4. Pentanomial PGN parsing oracle across all 5 buckets.
    pgn_cases = [
        ("1-0", "0-1", +2),
        ("1-0", "1/2-1/2", +1),
        ("1/2-1/2", "1/2-1/2", 0),
        ("1-0", "1-0", 0),
        ("1/2-1/2", "1-0", -1),
        ("0-1", "1-0", -2),
    ]
    for r1, r2, exp_diff in pgn_cases:
        pgn = (
            f'[Event "t"]\n[White "Plus"]\n[Black "Minus"]\n[Result "{r1}"]\n\n{r1}\n\n'
            f'[Event "t"]\n[White "Minus"]\n[Black "Plus"]\n[Result "{r2}"]\n\n{r2}\n'
        )
        diff, games = parse_pentanomial_pair(pgn, "Plus")
        assert games == 2 and diff == exp_diff, f"bad parse for {r1},{r2}: {(diff, games)}"

    # 5. Synthetic quadratic convergence (async W=4, B=4) + exact --resume parity (W=1).
    with tempfile.TemporaryDirectory(prefix="finn_spsa_test_") as td:
        tdir = Path(td)
        conv_specs = [
            ParamSpec(f"x{i}", 50.0, 0.0, 100.0, 8.0, 0.08, True, "FINN_TUNE_PARAMS")
            for i in range(6)
        ] + [
            ParamSpec("f0", 100.0, 0.0, 200.0, 16.0, 0.08, False, "FINN_ORACLE_CFG"),
            ParamSpec("tm0", 25.0, 10.0, 40.0, 3.0, 0.08, True, "FINN_TM_PARAMS"),
        ]
        targets = [78.0, 22.0, 85.0, 18.0, 72.0, 30.0, 155.0, 34.0]
        init_dist = math.sqrt(sum((s.init - t) ** 2 for s, t in zip(conv_specs, targets)))

        conv_sched = ScheduleParams(total_pairs=640, stability_a=64.0)
        conv_coord = SpsaCoordinator(
            specs=conv_specs,
            schedule=conv_sched,
            openings=["startpos"],
            mode="cpu",
            batch_pairs=4,
            seed=777,
            out_json=tdir / "conv.json",
            base_envs={},
        )
        conv_eval = MockQuadraticEvaluator(conv_specs, targets, elo_scale=600.0, seed=999)
        res = run_async_pool(conv_coord, conv_eval, num_workers=4, quiet=True)
        final_dist = math.sqrt(sum((v - t) ** 2 for v, t in zip(res["theta"], targets)))
        assert final_dist < 0.30 * init_dist, (
            f"SPSA failed to converge on quadratic oracle: init={init_dist:.2f} final={final_dist:.2f}"
        )
        assert res["completed_pairs"] == 640
        assert sum(res["penta"]) == 640

        full_path = tdir / "full.json"
        split_path = tdir / "split.json"
        sched_full = ScheduleParams(total_pairs=48, stability_a=4.8)
        coord_full = SpsaCoordinator(
            specs=conv_specs,
            schedule=sched_full,
            openings=["fenA", "fenB", "fenC"],
            mode="hybrid",
            batch_pairs=4,
            seed=31415,
            out_json=full_path,
            base_envs={"FINN_TUNE_PARAMS": "rfp_d=72"},
        )
        eval_det = MockQuadraticEvaluator(conv_specs, targets, elo_scale=400.0, seed=2718)
        res_full = run_async_pool(coord_full, eval_det, num_workers=1, quiet=True)

        coord_p1 = SpsaCoordinator(
            specs=conv_specs,
            schedule=sched_full,
            openings=["fenA", "fenB", "fenC"],
            mode="hybrid",
            batch_pairs=4,
            seed=31415,
            out_json=split_path,
            base_envs={"FINN_TUNE_PARAMS": "rfp_d=72"},
        )
        for _ in range(24):
            s = coord_p1.next_sample()
            assert s is not None
            coord_p1.submit_outcome(eval_det(0, s), quiet=True)
        coord_p1.flush_and_finalize(quiet=True)

        coord_p2 = SpsaCoordinator(
            specs=conv_specs,
            schedule=sched_full,
            openings=["fenA", "fenB", "fenC"],
            mode="hybrid",
            batch_pairs=4,
            seed=999999,
            out_json=split_path,
            base_envs={"FINN_TUNE_PARAMS": "rfp_d=72"},
        )
        coord_p2.load_checkpoint(split_path)
        assert coord_p2.completed_pairs == 24
        res_resumed = run_async_pool(coord_p2, eval_det, num_workers=1, quiet=True)
        assert res_resumed["completed_pairs"] == res_full["completed_pairs"] == 48
        assert res_resumed["updates"] == res_full["updates"]
        assert res_resumed["penta"] == res_full["penta"]
        assert res_resumed["theta"] == res_full["theta"], (
            f"resume theta mismatch: {res_resumed['theta']} vs {res_full['theta']}"
        )
        assert res_resumed["env_by_group"] == res_full["env_by_group"]

    print(
        f"SPSA_SELF_TEST_OK conv_dist={init_dist:.2f}->{final_dist:.2f} "
        f"resume_exact=true params_cpu_core={len(CPU_CORE_TUNE_SPECS) + len(TM_SPECS)} "
        f"params_hybrid={len(HYBRID_ORACLE_SPECS) + len(TM_SPECS)}",
        flush=True,
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async worker-pool SPSA tuner for Finn AbOnly (CPU) and AbPrimary (Hybrid GPU)."
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in SPSA unit/oracle verification suite")
    parser.add_argument("--dry-run", action="store_true", help="Run async pool with synthetic mock evaluator")
    parser.add_argument("--mode", choices=("cpu", "hybrid"), default="cpu")
    parser.add_argument("--param-set", choices=("core", "extended"), default="core")
    parser.add_argument("--params-json", type=Path, default=None, help="Optional JSON file overriding parameter specs")
    parser.add_argument("--no-tm", action="store_true", help="Exclude FINN_TM_PARAMS from tuning")

    parser.add_argument("--finn-bin", type=Path, default=None)
    parser.add_argument("--fastchess", type=Path, default=None)
    parser.add_argument("--nnue", type=Path, default=None)
    parser.add_argument("--small-nnue", type=Path, default=None)
    parser.add_argument("--weights", type=Path, default=None, help="GPU transformer .finn weights (required for hybrid)")
    parser.add_argument("--syzygy", type=Path, default=None)
    parser.add_argument("--epd", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=Path("/tmp/finn_spsa_async.json"))
    parser.add_argument("--resume", type=Path, default=None, help="Resume from an existing checkpoint JSON")

    parser.add_argument("--total-pairs", type=int, default=4000)
    parser.add_argument("--batch-pairs", type=int, default=4, help="Async update batch size B (pairs)")
    parser.add_argument("--workers", type=int, default=0, help="Worker thread count (0=auto)")
    parser.add_argument("--gpus", type=str, default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs for hybrid mode")
    parser.add_argument("--slots-per-gpu", type=int, default=2, help="Concurrent match slots per GPU in hybrid mode")

    parser.add_argument("--threads", type=int, default=0, help="Engine UCI Threads per match (0=1 cpu / 4 hybrid)")
    parser.add_argument("--hash-mb", type=int, default=0, help="Engine Hash MB (0=64 cpu / 128 hybrid)")
    parser.add_argument("--move-overhead", type=int, default=25)
    parser.add_argument("--tc", type=str, default="2+0.03")

    parser.add_argument("--alpha", type=float, default=0.602)
    parser.add_argument("--gamma", type=float, default=0.101)
    parser.add_argument("--stability-a", type=float, default=0.0, help="OpenBench A constant (0 = 0.1 * total_pairs)")
    parser.add_argument("--r-end", type=float, default=None, help="Override per-parameter final learning rate ratio")

    parser.add_argument("--init-tune-env", type=str, default="")
    parser.add_argument("--init-tm-env", type=str, default="")
    parser.add_argument("--init-oracle-env", type=str, default="")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--log-every", type=int, default=1)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    has_small = args.small_nnue is not None and args.small_nnue.is_file()
    specs = build_specs(
        mode=args.mode,
        param_set=args.param_set,
        has_small_nnue=has_small,
        params_json=args.params_json,
        include_tm=not args.no_tm,
    )

    base_envs: dict[str, str] = {}
    if args.init_tune_env:
        base_envs["FINN_TUNE_PARAMS"] = args.init_tune_env
    if args.init_tm_env:
        base_envs["FINN_TM_PARAMS"] = args.init_tm_env
    if args.init_oracle_env:
        base_envs["FINN_ORACLE_CFG"] = args.init_oracle_env
    init_theta = apply_init_overrides(specs, base_envs)

    gpus = [int(tok.strip()) for tok in args.gpus.split(",") if tok.strip()]
    if args.workers > 0:
        num_workers = args.workers
    elif args.mode == "hybrid":
        num_workers = max(1, len(gpus) * max(1, args.slots_per_gpu))
    else:
        num_workers = max(1, (os.cpu_count() or 4) // 2)

    openings: list[str] = []
    if args.epd is not None and args.epd.is_file():
        openings = [ln.strip() for ln in args.epd.read_text(encoding="utf-8").splitlines() if ln.strip()]
    elif not args.dry_run:
        raise SystemExit("error: --epd is required unless --dry-run or --self-test is set")

    stability_a = args.stability_a if args.stability_a > 0.0 else 0.1 * max(1, args.total_pairs)
    schedule = ScheduleParams(
        total_pairs=args.total_pairs,
        stability_a=stability_a,
        alpha=args.alpha,
        gamma=args.gamma,
        r_end_override=args.r_end,
    )

    coord = SpsaCoordinator(
        specs=specs,
        schedule=schedule,
        openings=openings,
        mode=args.mode,
        batch_pairs=args.batch_pairs,
        seed=args.seed,
        out_json=args.out_json,
        base_envs=base_envs,
        init_theta=init_theta,
        log_every=args.log_every,
    )
    if args.resume is not None:
        if not args.resume.is_file():
            raise SystemExit(f"error: resume checkpoint not found: {args.resume}")
        coord.load_checkpoint(args.resume)
        print(
            f"[SPSA] resumed from {args.resume} at pairs={coord.completed_pairs}/{args.total_pairs} "
            f"updates={coord.updates}",
            flush=True,
        )

    scratch_root: Path | None = None
    try:
        if args.dry_run:
            rng_t = random.Random(args.seed + 17)
            targets = [
                clamp_float(s.init + rng_t.uniform(-2.0, 2.0) * s.c0, s.lo, s.hi)
                for s in specs
            ]
            evaluator: Callable[[int, PairSample], PairOutcome] = MockQuadraticEvaluator(
                specs=specs,
                targets=targets,
                elo_scale=250.0,
                seed=args.seed + 31,
            )
            print(
                f"[SPSA] dry-run mode={args.mode} params={len(specs)} workers={num_workers} "
                f"batch={args.batch_pairs} total_pairs={args.total_pairs} A={stability_a:.1f}",
                flush=True,
            )
        else:
            for req_name, req_val in (
                ("--finn-bin", args.finn_bin),
                ("--fastchess", args.fastchess),
                ("--nnue", args.nnue),
            ):
                if req_val is None or not req_val.is_file():
                    raise SystemExit(f"error: {req_name} must point to an existing file")
            if args.mode == "hybrid" and (args.weights is None or not args.weights.is_file()):
                raise SystemExit("error: --weights is required in --mode hybrid")

            threads = args.threads if args.threads > 0 else (4 if args.mode == "hybrid" else 1)
            hash_mb = args.hash_mb if args.hash_mb > 0 else (128 if args.mode == "hybrid" else 64)
            scratch_root = Path(tempfile.mkdtemp(prefix="finn_spsa_async_"))
            evaluator = FastchessPairEvaluator(
                finn_bin=args.finn_bin,
                fastchess_bin=args.fastchess,
                nnue=args.nnue,
                small_nnue=args.small_nnue,
                weights=args.weights,
                syzygy=args.syzygy,
                mode=args.mode,
                tc=args.tc,
                threads=threads,
                hash_mb=hash_mb,
                move_overhead=args.move_overhead,
                gpus=gpus,
                scratch_root=scratch_root,
            )
            print(
                f"[SPSA] live mode={args.mode} params={len(specs)} workers={num_workers} "
                f"batch={args.batch_pairs} total_pairs={args.total_pairs} tc={args.tc} "
                f"threads={threads} hash={hash_mb}MB gpus={gpus if args.mode == 'hybrid' else 'none'}",
                flush=True,
            )

        final_payload = run_async_pool(coord, evaluator, num_workers=num_workers, quiet=False)
    finally:
        if scratch_root is not None:
            shutil.rmtree(scratch_root, ignore_errors=True)

    envs_summary = " | ".join(f"{k}={v}" for k, v in sorted(final_payload["env_by_group"].items()))
    print(
        f"SPSA_ASYNC_DONE mode={args.mode} pairs={final_payload['completed_pairs']} "
        f"updates={final_payload['updates']} wall={final_payload['wall_s']}s "
        f"out={args.out_json}\n{envs_summary}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
