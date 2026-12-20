# Universal Brain Model

Frozen iEEG encoder of the Universal Brain Model (Banville et al., 2026;
[code](https://github.com/facebookresearch/universal-brain),
[weights](https://huggingface.co/facebook/universal-brain-base), CC BY-NC 4.0) as a
feature extractor for the linear probe.

## What lives where

| File | Job |
|---|---|
| `integration.py` | Model constructor `universal_brain_encoder`; wrapper with `encode_features(x, xyz_id)` |
| `preprocessing.py` | Data preprocessor `universal_brain_robust_scale` |
| `pretrained_model/<size>/` | Local copy of a release (`config.json`, `model.safetensors`); not in git |
| `scripts/setup_universal_brain_env.sh` | Builds the environment and downloads weights, fsaverage, NLTK data |
| `scripts/generate_universal_brain_configs.py` | Writes `configs/foundation_models/universal_brain/` from the DIVER configs |
| `submit_universal_brain.sh` | Slurm wrapper that runs `main.py` in that environment, offline |

## Environment

The `universal-brain` package needs Python >= 3.12 and its own versions of `mne`,
`numpy` and `pandas`, so it has a separate environment. This module imports the package
only when the model is built. Building the encoder reads MNE's `fsaverage`; set
`SUBJECTS_DIR` to the folder that holds it when the node has no network.

## Input the encoder expects, and what the benchmark gives it

| Item | Pretraining | Here |
|---|---|---|
| Sampling rate | 500 Hz | `target_sr: 500` |
| Filter | band-pass 0.1-200 Hz, notch 50 and 60 Hz | not re-applied; the dataset's own preprocessing is used |
| Scaling | RobustScaler per channel over the recording, clip at +-20 | `universal_brain_robust_scale`: per channel over the windows of one lag (or chunk), clip at +-20 |
| Window | 8 s, at most 64 channels of one subject | `window_width` of the config (1 s = 2 tokens per channel); all selected channels |
| Position | MNI, metres x 4.348 | `xyz_id` (MNI152NLin2009aSym, mm) x 1e-3 x factor from the checkpoint; unknown -> 0 |
| Channel type | index of the MNE type | `channel_type` (`ecog` for Podcast) |
| Region | DKT label where known | not given (unknown) |

Output: one 768-dimensional token (base) per channel and 0.5-s patch. `pooling: flatten`
concatenates all tokens, as the DIVER `flatten_linear` probe does; `pooling: mean`
averages them.

## Pretraining overlap with the benchmark

`Zada2025Podcast` is in the iEEG pretraining list of the released checkpoints
(`universal_brain/configs/ieeg.yaml`, studies with stimuli). The encoder was therefore
trained on the Podcast recordings, with the speech and text features of the stimulus as
targets. Podcast scores of this model are not held-out scores. Brain Treebank is not in
that list.
