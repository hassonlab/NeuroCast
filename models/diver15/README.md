# DIVER-1.5 (BTB-64) integration

Frozen feature extractor for the DIVER-1.5 paper model, released for review under the
name PUPPET. Pretraining data: Brain Treebank only (Podcast is not in it).

| File | What it does |
|---|---|
| `integration.py` | `diver15_encoder` constructor and `Diver15FeatureExtractor.encode_features` |
| `release/` | not in git: `puppet/` (inference package) and `weights/<name>.pt + .yaml` |

The release is licensed for peer review only. Do not commit `release/`.

## Pretraining input vs. what the benchmark gives

| Step | Model's own pipeline | Here |
|---|---|---|
| Unit, rate | microvolts, 500 Hz | same (`signal_unit: uV`, `target_sr: 500`) |
| Filter | high-pass 0.5 Hz + line notch | not re-applied; dataset preprocessing is used |
| Reference | Laplacian within one sEEG shaft | none (ECoG grids and strips have no shaft) |
| Channels | one subject per window | 183 electrodes of 9 subjects in one window (supersubject) |
| Read-out | block 1 + final norm, summary + patch tokens, logistic regression | same tokens, the benchmark's linear probe |

Configs: `python scripts/generate_diver15_configs.py` writes
`configs/foundation_models/diver15/` from the DIVER-1 probe configs.
