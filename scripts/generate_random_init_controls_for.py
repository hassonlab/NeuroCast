#!/usr/bin/env python3
"""Generate random-initialisation controls for chosen foundation models.

For each model's supersubject, persubject_concat and single-subject (subjectN_full)
config, write a copy whose
foundation encoder has ``random_init: true`` (weights replaced after loading) to
``configs/controls/foundation_random_init/<model>_<task>_<variant>.yml``. Unlike
``generate_foundation_random_init_configs.py`` it touches only the named models and
keeps the template's lag grid.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
FOUNDATION_ROOT = REPO_ROOT / "configs" / "foundation_models"
CONTROL_ROOT = REPO_ROOT / "configs" / "controls" / "foundation_random_init"
VARIANT_GLOBS = ("supersubject", "persubject_concat", "subject*_full")


def to_random_init(cfg: dict) -> dict:
    """Return the config with every foundation encoder spec set to random_init."""
    cfg = yaml.safe_load(yaml.safe_dump(cfg))
    specs = [
        params["foundation_model_spec"]
        for params in cfg["task_config"]["data_params"]["preprocessor_params"]
        if isinstance(params, dict) and "foundation_model_spec" in params
    ]
    if not specs:
        raise ValueError("config has no foundation_model_spec")
    for spec in specs:
        spec["random_init"] = True
    cfg["trial_name"] = cfg["trial_name"] + "_random_init"
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    written = 0
    for model in args.models:
        for variant in VARIANT_GLOBS:
            for source in sorted((FOUNDATION_ROOT / model).glob(f"*/{variant}.yml")):
                cfg = to_random_init(yaml.safe_load(source.read_text()))
                target = CONTROL_ROOT / f"{model}_{source.parent.name}_{source.stem}.yml"
                target.write_text(yaml.safe_dump(cfg, sort_keys=False))
                written += 1
    print(f"written={written} -> {CONTROL_ROOT}")


if __name__ == "__main__":
    main()
