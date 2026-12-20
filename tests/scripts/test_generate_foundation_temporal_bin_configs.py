from pathlib import Path

import yaml

from scripts.generate_foundation_temporal_bin_configs import build_config

SOURCE = Path("configs/foundation_models")


def _bins(config):
    steps = config["task_config"]["data_params"]["preprocessor_params"]
    return steps[-1]["foundation_model_spec"]["params"]["temporal_patches_to_keep"]


def test_variant_changes_only_time_bins_and_trial_name():
    for model in ("brainbert", "diver"):
        source = yaml.safe_load((SOURCE / model / "pos" / "subject3_full.yml").read_text())
        variant = build_config(source, model, 3)

        assert _bins(source) == 1
        assert _bins(variant) == 3
        assert variant["trial_name"] == f"{model}_3bins_subject3_full_pos"

        variant["trial_name"] = source["trial_name"]
        steps = variant["task_config"]["data_params"]["preprocessor_params"]
        steps[-1]["foundation_model_spec"]["params"]["temporal_patches_to_keep"] = 1
        assert variant == source


def test_committed_variants_match_generator():
    for path in sorted(Path("configs/foundation_models_3bins").glob("*/*/*.yml")):
        model = path.parts[2]
        source_path = SOURCE / Path(*path.parts[2:])
        expected = build_config(yaml.safe_load(source_path.read_text()), model, 3)
        assert yaml.safe_load(path.read_text()) == expected, path
