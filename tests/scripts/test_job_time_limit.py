from pathlib import Path

import pytest

from scripts.job_time_limit import (
    DEFAULT_LIMITS_PATH,
    estimate_hours,
    fit_logs,
    hours_per_unit,
    load_limits,
    measured_key,
    parse_overrides,
    slurm_time,
    time_flag,
    work_units,
)

CONFIG = "configs/foundation_models/diver/volume_level/subject3_full.yml"
LAG_CFG = {"training_params": {"min_lag": -1000, "max_lag": 1100, "lag_step_size": 100}}
LIMITS = {
    "margin": 1.5,
    "round_minutes": 15,
    "min_hours": 0.5,
    "max_hours": 15,
    "default_hours": 15,
    "measured": {measured_key(CONFIG): {"hours_per_lag": 0.2}},
    "aliases": [
        {
            "pattern": "^configs/foundation_models_10bins/diver/",
            "replace": "configs/foundation_models/diver/",
            "factor": 2.0,
        }
    ],
}


def test_work_units_counts_lags_and_honours_overrides():
    assert work_units(LAG_CFG, {}) == 21
    overrides = parse_overrides(
        ["--training_params.min_lag=0", "--training_params.max_lag=500"]
    )
    assert work_units(LAG_CFG, overrides) == 5
    assert work_units(LAG_CFG, parse_overrides(["--training_params.lag=200"])) == 1


def test_work_units_reads_shared_params_and_scales_per_subject_runs():
    cfg = {
        "run_mode": "per_subject",
        "shared_params": {
            "training_params": LAG_CFG["training_params"],
            "task_config": {"data_params": {"subject_ids": [1, 2, 3, 4]}},
        },
    }
    assert work_units(cfg, {}) == 21
    overrides = parse_overrides(["--task_config.data_params.subject_ids=[2]"])
    assert work_units(cfg, overrides) == pytest.approx(21 / 4)


def test_measured_entries_pool_subjects_and_aliases_apply_factor():
    other_subject = CONFIG.replace("subject3", "subject7")
    assert hours_per_unit(other_subject, LIMITS) == (0.2, "measured")

    variant = CONFIG.replace("foundation_models/", "foundation_models_10bins/")
    rate, source = hours_per_unit(variant, LIMITS)
    assert rate == pytest.approx(0.4)
    assert source.startswith("alias of")

    assert hours_per_unit("configs/unknown.yml", LIMITS) == (None, "default")


def test_adjustments_scale_measured_and_aliased_rates():
    limits = {
        **LIMITS,
        "adjustments": [{"pattern": "diver/", "factor": 3.0, "reason": "slow"}],
    }
    rate, source = hours_per_unit(CONFIG, limits)
    assert rate == pytest.approx(0.6)
    assert source == "measured x3 (slow)"

    variant = CONFIG.replace("foundation_models/", "foundation_models_10bins/")
    assert hours_per_unit(variant, limits)[0] == pytest.approx(1.2)
    assert hours_per_unit("configs/unknown.yml", limits) == (None, "default")


def test_committed_diver_supersubject_adjustment_applies_only_to_supersubject():
    limits = load_limits()
    super_cfg = "configs/foundation_models/diver/pos/supersubject.yml"
    assert "x3" in hours_per_unit(super_cfg, limits)[1]
    assert "x3" in hours_per_unit(
        "configs/controls/foundation_random_init/diver_pos_supersubject.yml", limits
    )[1]
    assert hours_per_unit(
        "configs/foundation_models/diver/pos/subject3_full.yml", limits
    )[1] == "measured"
    assert hours_per_unit(
        "configs/foundation_models/brainbert/pos/supersubject.yml", limits
    )[1] == "measured"


def test_estimate_applies_margin_rounding_and_clamps():
    # 0.2 h/lag x 21 lags x 1.5 = 6.3 h -> rounded up to 6.5 h.
    assert estimate_hours(CONFIG, [], LIMITS) == (6.5, "measured")
    # One lag: 0.3 h -> 0.5 h floor.
    assert estimate_hours(CONFIG, ["--training_params.lag=0"], LIMITS)[0] == 0.5
    slow = {**LIMITS, "measured": {measured_key(CONFIG): {"hours_per_lag": 5.0}}}
    assert estimate_hours(CONFIG, [], slow)[0] == 15
    assert estimate_hours("configs/unknown.yml", [], LIMITS) == (15, "default")


def test_slurm_time_and_committed_limits_file():
    assert slurm_time(6.5) == "06:30:00"
    assert slurm_time(0.25) == "00:15:00"
    flag = time_flag(CONFIG, limits_path=DEFAULT_LIMITS_PATH)
    assert flag.startswith("--time=") and flag != "--time=15:00:00"


def test_fit_logs_keeps_worst_rate_per_condition(tmp_path: Path):
    def log(name, args, seconds):
        (tmp_path / name).write_text(
            f"main.py --config {CONFIG}{args}\nElapsed Time: {seconds} seconds\n"
        )

    log("a-20261205-000000.out", "", 21 * 360)  # 0.1 h/lag
    log(
        "b-20261205-000001.out",
        " --training_params.min_lag=0 --training_params.max_lag=500",
        5 * 720,
    )  # 0.2 h/lag
    log("c-20261101-000000.out", " --training_params.lag=0", 3600)  # too old
    (tmp_path / "unfinished-20261205-000002.out").write_text(
        f"main.py --config {CONFIG}\n"
    )

    fitted = fit_logs(tmp_path, since="20261205")
    assert fitted == {
        measured_key(CONFIG): {"hours_per_lag": 0.2, "jobs": 2, "max_job_hours": 2.1}
    }
