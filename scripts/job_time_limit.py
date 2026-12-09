#!/usr/bin/env python3
"""Pick a Slurm --time limit for one benchmark job from measured run times.

Run time grows with the number of lags a job trains (and, for per-subject run
modes, with the number of subjects), so `job_time_limits.yaml` stores hours per
unit of work rather than hours per job:

    unit = lags in the job x (subjects in the job / subjects in the config)

The limit for a job is `hours_per_unit x units x margin`, rounded up and clamped
to [min_hours, max_hours]. Lag and subject overrides on the command line are
honoured, so lag-split and per-subject submissions get proportionally shorter
limits.

Lookup order for a config path:
  1. `measured` entries (exact path or glob), written by --fit-logs.
  2. `aliases`: regex rewrites to a measured config, times a factor. Used for
     configs with no measurements yet (e.g. new time-bin variants, controls).
  3. `default_hours` for the whole job.
A found rate is then multiplied by every matching `adjustments` factor, for
configs whose measurements are known to be stale.

Usage:
  python scripts/job_time_limit.py --config CONFIG [-- OVERRIDES...]
      prints e.g. --time=02:15:00
  python scripts/job_time_limit.py --fit-logs logs [--since 20261205]
      updates the `measured` section from Slurm logs written by submit.sh
"""

from __future__ import annotations

import argparse
import fnmatch
import math
import re
import sys
from pathlib import Path
from typing import Mapping, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIMITS_PATH = REPO_ROOT / "job_time_limits.yaml"
SUBJECT_FULL_RE = re.compile(r"subject[1-9]_full\.yml$")
LOG_DATE_RE = re.compile(r"-(\d{8})-\d{6}\.out$")

HEADER = """\
# Slurm time limits per job, used by `make train-config`/`train-all` and the
# foundation control submitters. See scripts/job_time_limit.py.
#
# `measured` is regenerated from logs; edit settings, `aliases` and
# `adjustments` by hand (drop an adjustment once its configs have been refitted):
#   python scripts/job_time_limit.py --fit-logs logs --since YYYYMMDD
"""


def parse_overrides(args: Sequence[str]) -> dict:
    """Same `--a.b=value` convention as utils.config_utils.parse_override_args."""
    overrides = {}
    for arg in args:
        if arg.startswith("--") and "=" in arg:
            key, value = arg[2:].split("=", 1)
            if key and value:
                overrides[key] = yaml.safe_load(value)
    return overrides


def _lookup(cfg: Mapping, overrides: Mapping, section: str, key: str):
    for prefix in ("", "shared_params."):
        name = f"{prefix}{section}.{key}"
        if name in overrides:
            return overrides[name]
    for root in (cfg, cfg.get("shared_params") or {}):
        value = (root.get(section) or {}).get(key)
        if value is not None:
            return value
    return None


def _task_lookup(cfg: Mapping, overrides: Mapping, key: str):
    for prefix in ("", "shared_params."):
        name = f"{prefix}task_config.data_params.{key}"
        if name in overrides:
            return overrides[name]
    for root in (cfg, cfg.get("shared_params") or {}):
        value = ((root.get("task_config") or {}).get("data_params") or {}).get(key)
        if value is not None:
            return value
    return None


def work_units(cfg: Mapping, overrides: Mapping) -> float:
    """Lags trained by the job, scaled by the share of subjects it runs."""
    get = lambda key: _lookup(cfg, overrides, "training_params", key)  # noqa: E731
    if get("lag") is not None:
        lags = 1
    else:
        min_lag, max_lag, step = get("min_lag"), get("max_lag"), get("lag_step_size")
        if None in (min_lag, max_lag, step) or step <= 0:
            lags = 1
        else:
            lags = max(1, len(range(int(min_lag), int(max_lag), int(step))))

    fraction = 1.0
    run_mode = overrides.get("run_mode", cfg.get("run_mode"))
    if run_mode == "per_subject":
        configured = _task_lookup(cfg, {}, "subject_ids")
        requested = _task_lookup(cfg, overrides, "subject_ids")
        if configured and requested:
            fraction = min(1.0, len(requested) / len(configured))
    return lags * fraction


def measured_key(config: str) -> str:
    """Pool subject1_full..subject9_full runs of one condition under a glob."""
    return SUBJECT_FULL_RE.sub("subject[1-9]_full.yml", config)


def _match_measured(config: str, measured: Mapping) -> Mapping | None:
    if config in measured:
        return measured[config]
    for pattern, entry in measured.items():
        if fnmatch.fnmatchcase(config, pattern):
            return entry
    return None


def _base_hours_per_unit(config: str, limits: Mapping) -> tuple[float | None, str]:
    measured = limits.get("measured") or {}
    entry = _match_measured(config, measured)
    if entry:
        return float(entry["hours_per_lag"]), "measured"
    for alias in limits.get("aliases") or []:
        if re.search(alias["pattern"], config):
            target = re.sub(alias["pattern"], alias["replace"], config)
            entry = _match_measured(target, measured)
            if entry:
                factor = float(alias.get("factor", 1.0))
                return float(entry["hours_per_lag"]) * factor, f"alias of {target}"
    return None, "default"


def hours_per_unit(config: str, limits: Mapping) -> tuple[float | None, str]:
    """Measured or aliased rate, times every matching `adjustments` factor.

    Adjustments cover configs whose measurements are known to be stale (e.g.
    a mode change since the logs were fitted) without discarding them.
    """
    rate, source = _base_hours_per_unit(config, limits)
    if rate is None:
        return rate, source
    for adjustment in limits.get("adjustments") or []:
        if re.search(adjustment["pattern"], config):
            factor = float(adjustment["factor"])
            rate *= factor
            source += f" x{factor:g} ({adjustment.get('reason', adjustment['pattern'])})"
    return rate, source


def estimate_hours(
    config: str, override_args: Sequence[str], limits: Mapping
) -> tuple[float, str]:
    config = _relative(config)
    rate, source = hours_per_unit(config, limits)
    max_hours = float(limits.get("max_hours", 15))
    if rate is None:
        return min(float(limits.get("default_hours", max_hours)), max_hours), source
    with open(REPO_ROOT / config) as f:
        cfg = yaml.safe_load(f) or {}
    hours = rate * work_units(cfg, parse_overrides(override_args))
    hours *= float(limits.get("margin", 1.5))
    step = float(limits.get("round_minutes", 15)) / 60
    hours = math.ceil(hours / step - 1e-9) * step
    hours = max(float(limits.get("min_hours", 0.5)), hours)
    if hours > max_hours:
        print(
            f"warning: {config} needs ~{hours:.1f}h, capped at {max_hours}h; "
            "consider splitting its lags",
            file=sys.stderr,
        )
        hours = max_hours
    return hours, source


def slurm_time(hours: float) -> str:
    minutes = int(round(hours * 60))
    return f"{minutes // 60:02d}:{minutes % 60:02d}:00"


def time_flag(
    config: str | Path,
    override_args: Sequence[str] = (),
    limits_path: Path = DEFAULT_LIMITS_PATH,
) -> str:
    """`--time=HH:MM:SS` for one job; for use by submission scripts."""
    hours, _ = estimate_hours(str(config), override_args, load_limits(limits_path))
    return f"--time={slurm_time(hours)}"


def load_limits(path: Path = DEFAULT_LIMITS_PATH) -> dict:
    if not path.exists():
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _relative(config: str) -> str:
    path = Path(config)
    if path.is_absolute():
        try:
            return str(path.relative_to(REPO_ROOT))
        except ValueError:
            return config
    return str(Path(config))


def parse_log(path: Path) -> tuple[str, list[str], float] | None:
    """(config, override args, elapsed hours) for a finished submit.sh log."""
    text = path.read_text(errors="ignore")
    command = re.search(r"^main\.py --config (\S+)(.*)$", text, re.MULTILINE)
    elapsed = re.search(r"^Elapsed Time: (\d+) seconds", text, re.MULTILINE)
    if not command or not elapsed:
        return None
    return command.group(1), command.group(2).split(), int(elapsed.group(1)) / 3600


def fit_logs(log_dir: Path, since: str | None) -> dict:
    """Worst observed hours per unit of work for each measured config key."""
    fitted: dict[str, dict] = {}
    for log in sorted(log_dir.glob("*.out")):
        date = LOG_DATE_RE.search(log.name)
        if since and date and date.group(1) < since:
            continue
        parsed = parse_log(log)
        if parsed is None:
            continue
        config, override_args, hours = parsed
        config = _relative(config)
        if not (REPO_ROOT / config).exists():
            continue
        with open(REPO_ROOT / config) as f:
            cfg = yaml.safe_load(f) or {}
        rate = hours / work_units(cfg, parse_overrides(override_args))
        entry = fitted.setdefault(
            measured_key(config), {"hours_per_lag": 0.0, "jobs": 0, "max_job_hours": 0.0}
        )
        entry["hours_per_lag"] = max(entry["hours_per_lag"], rate)
        entry["max_job_hours"] = max(entry["max_job_hours"], hours)
        entry["jobs"] += 1
    for entry in fitted.values():
        entry["hours_per_lag"] = math.ceil(entry["hours_per_lag"] * 1000) / 1000
        entry["max_job_hours"] = round(entry["max_job_hours"], 2)
    return fitted


def write_limits(path: Path, limits: Mapping) -> None:
    ordered = {k: v for k, v in limits.items() if k != "measured"}
    ordered["measured"] = dict(sorted((limits.get("measured") or {}).items()))
    with open(path, "w") as f:
        f.write(HEADER)
        yaml.safe_dump(ordered, f, sort_keys=False, default_flow_style=False)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", help="Config path to estimate a limit for.")
    parser.add_argument("--limits", type=Path, default=DEFAULT_LIMITS_PATH)
    parser.add_argument("--fit-logs", type=Path, help="Directory of submit.sh logs.")
    parser.add_argument("--since", help="Only fit logs stamped on/after YYYYMMDD.")
    parser.add_argument("--explain", action="store_true", help="Also print source.")
    args, override_args = parser.parse_known_args()
    override_args = [arg for arg in override_args if arg != "--"]

    limits = load_limits(args.limits)
    if args.fit_logs:
        fitted = fit_logs(args.fit_logs, args.since)
        limits.setdefault("measured", {}).update(fitted)
        write_limits(args.limits, limits)
        print(f"Updated {len(fitted)} measured entries in {args.limits}")
        return 0
    if not args.config:
        parser.error("--config or --fit-logs is required")

    hours, source = estimate_hours(args.config, override_args, limits)
    flag = f"--time={slurm_time(hours)}"
    print(f"{flag}  # {source}" if args.explain else flag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
