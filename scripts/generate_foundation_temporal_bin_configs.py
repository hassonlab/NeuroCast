#!/usr/bin/env python3
"""Generate BrainBERT and DIVER configs that keep several time bins per window.

The canonical foundation configs pool each window to one time bin
(`temporal_patches_to_keep: 1`). This script copies the supersubject and
subjectN_full configs of the reported tasks into a separate tree with a
different number of bins, so the control generators, which glob
`configs/foundation_models/`, do not pick them up.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "configs" / "foundation_models"
MODELS = ("brainbert", "diver")
EXCLUDED_TASKS = {"llm_embedding_pretraining"}
VARIANTS = ("supersubject", *(f"subject{i}_full" for i in range(1, 10)))


def output_root(num_bins: int) -> Path:
    return REPO_ROOT / "configs" / f"foundation_models_{num_bins}bins"


def build_config(source: dict, model: str, num_bins: int) -> dict:
    config = yaml.safe_load(yaml.safe_dump(source))
    steps = config["task_config"]["data_params"]["preprocessor_params"]
    foundation_params = steps[-1]["foundation_model_spec"]["params"]
    if "temporal_patches_to_keep" not in foundation_params:
        raise ValueError(f"{model} config has no temporal_patches_to_keep to change.")
    foundation_params["temporal_patches_to_keep"] = num_bins
    prefix = f"{model}_"
    if not config["trial_name"].startswith(prefix):
        raise ValueError(f"Unexpected trial name: {config['trial_name']}")
    config["trial_name"] = f"{model}_{num_bins}bins_{config['trial_name'][len(prefix):]}"
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-bins", type=int, default=3)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODELS,
        default=list(MODELS),
        help="Models to generate (the 10-bin tree is DIVER only).",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    written = 0
    for model in args.models:
        for task_dir in sorted((SOURCE_ROOT / model).iterdir()):
            if not task_dir.is_dir() or task_dir.name in EXCLUDED_TASKS:
                continue
            for variant in VARIANTS:
                source_path = task_dir / f"{variant}.yml"
                if not source_path.exists():
                    continue
                config = build_config(
                    yaml.safe_load(source_path.read_text()), model, args.num_bins
                )
                out_path = output_root(args.num_bins) / model / task_dir.name / source_path.name
                written += 1
                if args.dry_run:
                    print(out_path.relative_to(REPO_ROOT))
                    continue
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"{'Would write' if args.dry_run else 'Wrote'} {written} configs.")


if __name__ == "__main__":
    main()
