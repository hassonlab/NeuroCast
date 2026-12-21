# Exact Linear Probe Results: Meta UBM and DIVER-1.5

This page reports the Podcast results of two frozen encoders with the closed-form probe
`exact_linear_probe` of pull request #39: Meta UBM (Universal Brain Model) and DIVER-1.5, each
with pretrained weights and with random initialisation.

These results are separate from [Baseline and Cross-Model Results](baseline-results.md). That page
reports Linear, CNN, PopT, BrainBERT and DIVER from the files in
`benchmark-results/<model>/`. The results on this page come from new runs (December 2026) and are
stored in `benchmark-results/exact_probe_2026-12/`. Linear, CNN, PopT, BrainBERT and DIVER were
not rerun for this page.

> **Caution (2026-12-21): the DIVER-1.5 random-init scores on this page are not valid controls.**
> These runs used chunked preprocessing, and each chunk received a different random encoder. See
> "Known Issue: Random Init With Chunked Preprocessing". A rerun without chunks is in progress.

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
| Code | Commit `99378afc` (branch `exp/pr39-as-run`): pull request #39 head `d417e220` plus the Meta UBM and DIVER-1.5 integration files |

There are 64 conditions (2 encoders x 2 weight settings x 2 conditions x 8 tasks) from 72 jobs:
each of the 4 DIVER-1.5 `volume_level` conditions ran as 3 jobs over 3 lag ranges. Their rows are
merged into one `lag_performance.csv`, and the 3 job configs are kept as
`config_lags_from_<first lag>.yml`.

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
| persubject_concat | content_noncontent | 0.717 (400 ms; -4%) | **0.747 (100 ms)** | 0.548 (100 ms; -27%) | 0.715 (200 ms; -4%) |
| persubject_concat | gpt_surprise_multiclass | 0.643 (300 ms; -3%) | **0.663 (200 ms)** | 0.534 (-100 ms; -19%) | 0.655 (300 ms; -1%) |
| persubject_concat | iu_boundary | 0.881 (500 ms; -3%) | **0.904 (0 ms)** | 0.849 (200 ms; -6%) | 0.893 (0 ms; -1%) |
| persubject_concat | pos | 0.681 (300 ms; -6%) | **0.724 (300 ms)** | 0.543 (200 ms; -25%) | 0.710 (400 ms; -2%) |
| persubject_concat | sentence_onset | 0.917 (300 ms; -1%) | 0.928 (200 ms; 0%) | 0.892 (500 ms; -4%) | **0.928 (500 ms)** |
| persubject_concat | volume_level | 0.133 (1000 ms; -84%) | **0.808 (200 ms)** | 0.099 (-1000 ms; -88%) | 0.799 (300 ms; -1%) |
| persubject_concat | whisper_embedding | 0.723 (500 ms; -2%) | **0.734 (300 ms)** | 0.553 (400 ms; -25%) | 0.719 (300 ms; -2%) |
| persubject_concat | word_embedding | 0.751 (400 ms; -6%) | **0.803 (300 ms)** | 0.571 (100 ms; -29%) | 0.799 (400 ms; -1%) |
| supersubject | content_noncontent | 0.717 (400 ms; -3%) | **0.743 (100 ms)** | 0.547 (100 ms; -26%) | 0.718 (200 ms; -3%) |
| supersubject | gpt_surprise_multiclass | 0.643 (300 ms; -3%) | **0.664 (200 ms)** | 0.534 (-100 ms; -20%) | 0.656 (300 ms; -1%) |
| supersubject | iu_boundary | 0.881 (500 ms; -2%) | **0.896 (100 ms)** | 0.849 (300 ms; -5%) | 0.893 (0 ms; 0%) |
| supersubject | pos | 0.682 (300 ms; -5%) | **0.719 (300 ms)** | 0.543 (200 ms; -24%) | 0.711 (400 ms; -1%) |
| supersubject | sentence_onset | 0.917 (300 ms; -1%) | 0.926 (500 ms; 0%) | 0.892 (500 ms; -4%) | **0.928 (500 ms)** |
| supersubject | volume_level | 0.133 (1000 ms; -83%) | **0.800 (200 ms)** | 0.099 (-1000 ms; -88%) | 0.798 (300 ms; 0%) |
| supersubject | whisper_embedding | 0.725 (400 ms; -1%) | **0.731 (300 ms)** | 0.553 (400 ms; -24%) | 0.724 (300 ms; -1%) |
| supersubject | word_embedding | 0.752 (400 ms; -6%) | **0.800 (500 ms)** | 0.571 (100 ms; -29%) | 0.798 (300 ms; 0%) |

Meta UBM was pretrained on this Podcast dataset, so its Podcast scores are not held-out scores.
DIVER-1.5 was not pretrained on this dataset.

## Known Issue: Random Init With Chunked Preprocessing

With chunked preprocessing, `build_preprocessed_chunks` (`utils/dataset.py`) calls the
preprocessing functions once per chunk. `foundation_feature_cache` builds the encoder at every
call, and `_randomly_initialize_model` (`utils/model_utils.py`) draws new weights each time. The
seed is set once per lag, before the chunk loop. A random-init run with N chunks thus uses N
different random encoders, one per contiguous block of rows. The folds are also contiguous, so the
probe is trained and tested on features from different encoders. Pretrained runs load the same
weights in every chunk and are not affected.

This was found by code reading and from the pattern below; a run has not confirmed it yet. The
table compares the best-lag score of DIVER-1.5 random init on this page with an earlier run
without chunks (December 2026, dataset version 1.0.2 with a sub-01 rescaling, gradient-trained
single linear layer, whole-split scoring, `supersubject`, fold mean over 5 folds, one run each).
The earlier run differs in more than the chunk setting.

| task | chunks (this page) | DIVER-1.5 random init, earlier run, no chunks | DIVER-1.5 random init, this page |
| --- | --- | --- | --- |
| content_noncontent | 6 | 0.720 | 0.547 |
| gpt_surprise_multiclass | 6 | 0.647 | 0.534 |
| pos | 6 | 0.695 | 0.543 |
| whisper_embedding | 6 | 0.788 | 0.553 |
| word_embedding | 6 | 0.764 | 0.571 |
| sentence_onset | 3 | 0.920 | 0.892 |
| iu_boundary | 2 | 0.878 | 0.849 |
| volume_level | 24 | 0.043 | 0.099 |

Affected values on this page: all 16 DIVER-1.5 random-init entries of the summary table, the 2
Meta UBM random-init `volume_level` entries (5 chunks), and the random-init columns of the
sub-01 and penalty-grid checks below. The Meta UBM random-init entries of the other 7 tasks ran
without chunks.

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

| lag | DIVER-1.5, no rescaling (this page) | DIVER-1.5, sub-01 rescaled | DIVER-1.5 random init, no rescaling (this page) | DIVER-1.5 random init, sub-01 rescaled |
| --- | --- | --- | --- | --- |
| 0 ms | 0.7825 | 0.7903 | 0.5626 | 0.5615 |
| 100 ms | 0.7888 | 0.7958 | 0.5705 | 0.5690 |
| 200 ms | 0.7977 | 0.8029 | 0.5676 | 0.5664 |
| 300 ms | 0.7984 | 0.8027 | 0.5674 | 0.5637 |

The differences between Meta UBM and DIVER-1.5 in the summary table are of the same size on
several tasks. Other tasks, other lags, `persubject_concat` and Meta UBM were not checked.

A second limited check used a wider penalty grid (10^-10 to 10^4, 29 values) for DIVER-1.5 random
init, `word_embedding`, `supersubject`, lags 0 to 300 ms. The ROC-AUC was the same to 4 decimals at
all 4 lags. Other tasks and conditions were not checked with the wider grid.

## Source Files

- Exact lag-level metrics and run configs:
  `benchmark-results/exact_probe_2026-12/<model>/<weights>/<task>/<condition>/lag_performance.csv`
  and `config.yml`, where `<model>` is `universal_brain` or `diver15` and `<weights>` is
  `pretrained` or `random_init`
- Best lag, fold mean and SEM over folds of every condition:
  `benchmark-results/exact_probe_2026-12/best_lag.csv`
