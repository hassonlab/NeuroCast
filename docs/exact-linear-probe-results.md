# Exact Linear Probe Results: Meta UBM and DIVER-1.5

This page reports the Podcast results of two frozen encoders with the closed-form probe
`exact_linear_probe` of pull request #39: Meta UBM (Universal Brain Model) and DIVER-1.5, each
with pretrained weights and with random initialisation.

These results are separate from [Baseline and Cross-Model Results](baseline-results.md). That page
reports Linear, CNN, PopT, BrainBERT and DIVER from the files in
`benchmark-results/<model>/`. The results on this page come from new runs (December 2026) and are
stored in `benchmark-results/exact_probe_2026-12/`. Linear, CNN, PopT, BrainBERT and DIVER were
not rerun for this page.

> **Update (2026-12-28): the random-init scores that used chunked preprocessing were replaced.**
> In the first runs each chunk received a different random encoder. The 16 DIVER-1.5 random-init
> conditions and the 2 Meta UBM random-init `volume_level` conditions were rerun with one random
> encoder for all chunks. See "Random Init With Chunked Preprocessing (Fixed)".

## Setup

| Item | Value |
| --- | --- |
| Dataset | OpenNeuro ds005574 version 1.0.3, `derivatives/ecogprep` broadband files, 9 subjects, electrodes of `processed_data/all_subject_sig.csv` |
| sub-01 correction | None, as in pull request #39. See "Known Issue: sub-01 Scale" |
| Probe | `exact_linear_probe` (`models/exact_linear_probe.py`), default penalty grid (17 values) |
| Encoders | Meta UBM `base` and DIVER-1.5, frozen, raw signal at 500 Hz. Random init: the same encoder with random weights, one initialisation |
| Conditions | `supersubject`: one encoder pass over all electrodes (`mode: normal`). `persubject_concat`: one encoder pass per subject, features concatenated (`mode: per_subject_feature_concat`) |
| Lags | 21 lags, -1000 to +1000 ms in 100-ms steps |
| Folds and repeats | 5 folds; one run per condition; no seed repeats |
| Score | Column `test_<metric>_mean` of `lag_performance.csv`: the metric is computed once on the whole test split of each fold, then averaged over the 5 folds |
| Chunked preprocessing | DIVER-1.5 (pretrained and random init, both conditions): enabled at job submission with `--task_config.data_params.chunked_preprocessing.enabled=true` and `num_chunks` = 6 (`content_noncontent`, `gpt_surprise_multiclass`, `pos`, `whisper_embedding`, `word_embedding`), 3 (`sentence_onset`), 2 (`iu_boundary`), 24 (`volume_level`). This is not in the pull request #39 configs, which use chunks only for `volume_level` (5). Without chunks the DIVER-1.5 `word_embedding` job ran out of memory on a 40-GB GPU. Meta UBM: no chunks, except `volume_level` (5 chunks, from its config) |
| Code | Commit `99378afc` (branch `exp/pr39-as-run`): pull request #39 head `d417e220` plus the Meta UBM and DIVER-1.5 integration files. The 18 rerun random-init conditions: the same code plus the change of `build_preprocessed_chunks` (`utils/dataset.py`) that starts every chunk from the same random state |

There are 64 conditions (2 encoders x 2 weight settings x 2 conditions x 8 tasks) from 72 jobs:
each of the 4 DIVER-1.5 `volume_level` conditions ran as 3 jobs over 3 lag ranges. Their rows are
merged into one `lag_performance.csv`, and the 3 job configs are kept as
`config_lags_from_<first lag>.yml`. The rerun of 18 random-init conditions (2026-12-28) used 22
more jobs with the same settings, the same seed (42) and the same numbers of chunks.

Metrics by task:

- `content_noncontent`, `iu_boundary`, and `sentence_onset`: ROC-AUC
- `gpt_surprise_multiclass` and `pos`: multiclass ROC-AUC
- `word_embedding`: average word-level ROC-AUC
- `whisper_embedding`: pairwise accuracy
- `volume_level`: correlation

## Summary

The table reports the best lag for each encoder, task, and condition. Values in parentheses show
the best lag and, when present, the relative difference from the best column in that row. The
best lag is selected on the test score.

| condition | task | Meta UBM (random init) | Meta UBM | DIVER-1.5 (random init) | DIVER-1.5 |
| --- | --- | --- | --- | --- | --- |
| persubject_concat | content_noncontent | 0.717 (400 ms; -4%) | **0.747 (100 ms)** | 0.713 (400 ms; -5%) | 0.715 (200 ms; -4%) |
| persubject_concat | gpt_surprise_multiclass | 0.643 (300 ms; -3%) | **0.663 (200 ms)** | 0.642 (200 ms; -3%) | 0.655 (300 ms; -1%) |
| persubject_concat | iu_boundary | 0.881 (500 ms; -3%) | **0.904 (0 ms)** | 0.880 (200 ms; -3%) | 0.893 (0 ms; -1%) |
| persubject_concat | pos | 0.681 (300 ms; -6%) | **0.724 (300 ms)** | 0.691 (500 ms; -4%) | 0.710 (400 ms; -2%) |
| persubject_concat | sentence_onset | 0.917 (300 ms; -1%) | 0.928 (200 ms; 0%) | 0.914 (500 ms; -2%) | **0.928 (500 ms)** |
| persubject_concat | volume_level | 0.739 (500 ms; -9%) | **0.808 (200 ms)** | 0.743 (500 ms; -8%) | 0.799 (300 ms; -1%) |
| persubject_concat | whisper_embedding | 0.723 (500 ms; -2%) | **0.734 (300 ms)** | 0.707 (300 ms; -4%) | 0.719 (300 ms; -2%) |
| persubject_concat | word_embedding | 0.751 (400 ms; -6%) | **0.803 (300 ms)** | 0.756 (400 ms; -6%) | 0.799 (400 ms; -1%) |
| supersubject | content_noncontent | 0.717 (400 ms; -3%) | **0.743 (100 ms)** | 0.713 (400 ms; -4%) | 0.718 (200 ms; -3%) |
| supersubject | gpt_surprise_multiclass | 0.643 (300 ms; -3%) | **0.664 (200 ms)** | 0.642 (200 ms; -3%) | 0.656 (300 ms; -1%) |
| supersubject | iu_boundary | 0.881 (500 ms; -2%) | **0.896 (100 ms)** | 0.880 (200 ms; -2%) | 0.893 (0 ms; 0%) |
| supersubject | pos | 0.682 (300 ms; -5%) | **0.719 (300 ms)** | 0.691 (500 ms; -4%) | 0.711 (400 ms; -1%) |
| supersubject | sentence_onset | 0.917 (300 ms; -1%) | 0.926 (500 ms; 0%) | 0.914 (500 ms; -2%) | **0.928 (500 ms)** |
| supersubject | volume_level | 0.741 (500 ms; -7%) | **0.800 (200 ms)** | 0.743 (500 ms; -7%) | 0.798 (300 ms; 0%) |
| supersubject | whisper_embedding | 0.725 (400 ms; -1%) | **0.731 (300 ms)** | 0.707 (300 ms; -3%) | 0.724 (300 ms; -1%) |
| supersubject | word_embedding | 0.752 (400 ms; -6%) | **0.800 (500 ms)** | 0.756 (400 ms; -5%) | 0.798 (300 ms; 0%) |

Meta UBM was pretrained on this Podcast dataset, so its Podcast scores are not held-out scores.
DIVER-1.5 was not pretrained on this dataset.

## Random Init With Chunked Preprocessing (Fixed)

With chunked preprocessing, `build_preprocessed_chunks` (`utils/dataset.py`) calls the
preprocessing functions once per chunk. `foundation_feature_cache` builds the encoder at every
call, and `_randomly_initialize_model` (`utils/model_utils.py`) draws new weights each time. The
seed was set once per lag, before the chunk loop. A random-init run with N chunks thus used N
different random encoders, one per contiguous block of rows. The folds are also contiguous, so the
probe was trained and tested on features from different encoders. Pretrained runs load the same
weights in every chunk and were not affected. The configs of pull request #39 that use chunks with
`random_init: true` (`volume_level`) have the same behaviour.

Fix: `build_preprocessed_chunks` now saves the NumPy and PyTorch random states before the chunk
loop and restores them at the start of every chunk. All chunks of one lag then use the same random
encoder.

The 18 affected conditions were rerun with the fix (2026-12-28). The table shows the best-lag
score (fold mean over 5 folds, whole test split, one run, seed 42) before and after the fix. The
summary table and `benchmark-results/exact_probe_2026-12/` hold the values after the fix.

| encoder (random init) | task | chunks | supersubject, before | supersubject, after | persubject_concat, before | persubject_concat, after |
| --- | --- | --- | --- | --- | --- | --- |
| DIVER-1.5 | content_noncontent | 6 | 0.547 | 0.713 | 0.548 | 0.713 |
| DIVER-1.5 | gpt_surprise_multiclass | 6 | 0.534 | 0.642 | 0.534 | 0.642 |
| DIVER-1.5 | pos | 6 | 0.543 | 0.691 | 0.543 | 0.691 |
| DIVER-1.5 | whisper_embedding | 6 | 0.553 | 0.707 | 0.553 | 0.707 |
| DIVER-1.5 | word_embedding | 6 | 0.571 | 0.756 | 0.571 | 0.756 |
| DIVER-1.5 | sentence_onset | 3 | 0.892 | 0.914 | 0.892 | 0.914 |
| DIVER-1.5 | iu_boundary | 2 | 0.849 | 0.880 | 0.849 | 0.880 |
| DIVER-1.5 | volume_level | 24 | 0.099 | 0.743 | 0.099 | 0.743 |
| Meta UBM | volume_level | 5 | 0.133 | 0.741 | 0.133 | 0.739 |

The Meta UBM random-init entries of the other 7 tasks ran without chunks and were not rerun.
A DIVER-1.5 `word_embedding` job without chunks ran out of GPU memory in the probe on an 80-GB
GPU, so the rerun keeps the chunks.

## Known Issue: sub-01 Scale

Dataset version 1.0.3 sets the missing unit (uV) in the sub-01 EDF header and `channels.tsv`. The
`derivatives/ecogprep` files that the benchmark reads did not change: the sub-01 file is
byte-identical to the file of the earlier version. That file holds microvolt-sized numbers as
volts. The loader multiplies every subject by 10^6 (`signal_unit: uV`), so sub-01 is about 10^6
times larger than the other subjects (median |x| of the first 60 s: sub-01 2.3 x 10^7, sub-02 to
sub-09 20 to 44). DIVER-1.5 divides its input by a constant and has no per-channel scaling. Meta
UBM scales each channel (`universal_brain_robust_scale`).

A limited check measured the effect of a sub-01 rescaling in the loader. It covers only DIVER-1.5,
`word_embedding`, `supersubject`, lags 0 to 300 ms, one run each (fold-mean ROC-AUC):

| lag | DIVER-1.5, no rescaling (this page) | DIVER-1.5, sub-01 rescaled |
| --- | --- | --- |
| 0 ms | 0.7825 | 0.7903 |
| 100 ms | 0.7888 | 0.7958 |
| 200 ms | 0.7977 | 0.8029 |
| 300 ms | 0.7984 | 0.8027 |

The differences between Meta UBM and DIVER-1.5 in the summary table are of the same size on
several tasks. Other tasks, other lags, `persubject_concat` and Meta UBM were not checked. The
same check and a check of a wider penalty grid were also made for DIVER-1.5 random init, but with
the runs that had a different random encoder per chunk. Those values are not reported, and the
two checks were not repeated after the fix.

## Source Files

- Exact lag-level metrics and run configs:
  `benchmark-results/exact_probe_2026-12/<model>/<weights>/<task>/<condition>/lag_performance.csv`
  and `config.yml`, where `<model>` is `universal_brain` or `diver15` and `<weights>` is
  `pretrained` or `random_init`
- Best lag, fold mean and SEM over folds of every condition:
  `benchmark-results/exact_probe_2026-12/best_lag.csv`
