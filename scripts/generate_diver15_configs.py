#!/usr/bin/env python3
"""Generate DIVER-1.5 Podcast configs from the DIVER-1 frozen-probe configs.

Each output keeps the DIVER-1 config's task, data selection, probe and training settings
and replaces only the feature extractor, so the two models differ in the encoder alone.
Configs whose model is not the linear probe (LLM decoding) are skipped.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPO_ROOT / "configs" / "foundation_models" / "diver"
OUTPUT_ROOT = REPO_ROOT / "configs" / "foundation_models" / "diver15"
PROBE_CONSTRUCTOR = "exact_linear_probe"
# The DIVER-1 templates encode each subject apart in both variants; here the file name
# sets the mode, so "supersubject" gives the encoder all electrodes in one window.
MODE_BY_VARIANT = {"supersubject": "normal", "persubject_concat": "per_subject_feature_concat"}
SINGLE_SUBJECT_STEM = re.compile(r"subject\d+_full")


def mode_for(stem: str) -> str | None:
    """Feature mode for a template file name; None for a file this script does not convert."""
    if SINGLE_SUBJECT_STEM.fullmatch(stem):
        return "normal"  # one subject: the encoder gets that subject's electrodes in one window
    return MODE_BY_VARIANT.get(stem)


def _feature_cache_entry(diver_entry: dict, mode: str, weights: str) -> dict:
    """The foundation_feature_cache params with the DIVER-1.5 encoder."""
    return {
        "mode": mode,
        "batch_size": diver_entry.get("batch_size", 4),
        "foundation_model_spec": {
            "constructor_name": "diver15_encoder",
            "params": {
                "weights": weights,
                "read_depth": 1,
                "tap": "n_plus_org",
                "feature_cache": True,
            },
            "feature_cache": True,
            "per_subject_feature_concat": False,
            "sub_models": {},
        },
    }


def convert_config(diver_cfg: dict, mode: str, weights: str) -> dict | None:
    """Return the DIVER-1.5 version of one DIVER-1 config, or None to skip it."""
    if diver_cfg.get("model_spec", {}).get("constructor_name") != PROBE_CONSTRUCTOR:
        return None
    cfg = yaml.safe_load(yaml.safe_dump(diver_cfg))
    data_params = cfg["task_config"]["data_params"]
    params = data_params["preprocessor_params"]
    if data_params["preprocessing_fn_name"] != ["foundation_feature_cache"]:
        return None
    if data_params.get("target_sr") != 500 or data_params.get("signal_unit") != "uV":
        raise ValueError("DIVER-1.5 reads microvolts at 500 Hz; the template differs.")
    data_params["preprocessor_params"] = [_feature_cache_entry(params[0], mode, weights)]
    cfg["trial_name"] = cfg["trial_name"].replace("diver", "diver15", 1)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default="puppet_BTB64_s42")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    written = skipped = 0
    for source in sorted(SOURCE_ROOT.glob("*/*.yml")):
        mode = mode_for(source.stem)
        if mode is None:
            skipped += 1
            continue
        cfg = convert_config(yaml.safe_load(source.read_text()), mode, args.weights)
        if cfg is None:
            skipped += 1
            continue
        target = OUTPUT_ROOT / source.parent.name / source.name
        if not args.dry_run:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(yaml.safe_dump(cfg, sort_keys=False))
        written += 1
    print(f"written={written} skipped={skipped} -> {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
