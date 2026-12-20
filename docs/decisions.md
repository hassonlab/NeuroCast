# Decisions

This document records why major repository structures exist so future changes can preserve the intent behind the codebase.

## Configurable Data -> Preprocessor -> Model -> Training Loop Path

The current setup is built around a configurable path from data loading, to preprocessing, to model construction, to the shared training loop.

The purpose is to support arbitrary decoding models on the same ECoG language benchmark without requiring new users to modify the underlying training foundation. Users can define a task target, register a preprocessor, register a model constructor, and describe the experiment in YAML. The shared runtime then handles data loading, lagged slicing, fold creation, training, checkpointing, metrics, and result writing.

This keeps the core benchmark surface controlled and comparable while still allowing new foundation models and neural decoders to plug in through registries. It also lets model-specific details live in `models/` and task-specific target construction live in `tasks/`, instead of spreading custom logic through the training loop.

## Registry-Based Extension Points

Datasets, models, tasks, preprocessors, metrics, config setters, and model data getters are registered through `core/registry.py`. This choice makes the codebase extensible without hard-coding every supported component into `main.py`.

## Canonical Stimulus Events and Subject Neural Clocks

Task tables describe canonical stimulus events and targets. A dataset may optionally map those rows to a different onset array for each subject. Lag slicing intersects rows that are valid for every selected Raw, then slices each Raw using its own neural-clock onsets. This supports shared-stimulus combined runs without resampling or warping recordings onto an artificial common clock.

Dataset getters return MNE Raw objects and mark dataset-specific bad channels in `raw.info['bads']`; shared loading then handles configured dropping, resampling, unit conversion, and channel selection. Dataset preprocessing that affects referencing, such as Brain Treebank corrupted-channel removal before common-average reference, is performed when the reusable FIF artifact is built.

Brain Treebank artifact construction resamples each HDF5 electrode while reading when a target rate is requested. Full-movie source recordings are too large to safely stack and copy at 2048 Hz before downsampling; channel-wise resampling preserves the artifact builder's output rate while bounding peak memory.

## Canonical Word Labels

Reusable word-level label artifacts use unique `event_id`, stimulus-time `start`, and optional `end`, `word`, and task columns. Linguistic task getters are views over that table. Legacy Podcast paths and column aliases remain accepted, while new datasets can generate one table for surprisal, content/function, POS, and sentence-onset tasks.

## Foundation Preprocessor Pipelines

Foundation model configs list their ordered preprocessing steps directly and do not wrap them with `disk_cache_preprocessor`. They keep `config_setter_name: foundation_feature_cache` so nested foundation model settings are still prepared before training. Model-specific steps such as BrainBERT/PopT STFT are declared as explicit preprocessor entries with their own params instead of hidden `DataParams` flags.

Nested foundation specs used by `foundation_feature_cache` are feature-extraction-only specs. They set `feature_cache: true` and omit task-specific head/training parameters such as `output_dim`, decoder activation, dropout, MLP sizes, and freeze controls. Legacy `embedding_dim` values are stripped when encountered. This keeps feature-cache identities stable across benchmark tasks within the same foundation model family; the downstream `exact_linear_probe` remains responsible for task-specific output shape.

## Time-Pooled Foundation Features

Frozen foundation features are averaged over the time axis of each window before caching: BrainBERT and DIVER configs set `temporal_patches_to_keep: 1`, and PopT reduces time inside its encoder. Giving every probe one whole-window summary makes the comparison about the representations rather than how much within-window timing each probe can use, and keeps features at electrodes × model width. Model widths are intentionally not equalized. DIVER's pooling applies only with `feature_cache: true`, because its end-to-end finetune head is sized for the unpooled patch sequence.

BrainBERT and DIVER also have three-bin variants in `configs/foundation_models_3bins/`, and DIVER has a ten-bin variant in `configs/foundation_models_10bins/`, which measure how much within-window timing adds to each model's single-summary result (ten bins is DIVER's full 1 s patch sequence). BrainBERT has no ten-bin variant: its supersubject features would be ~1.4M columns and its volume-level jobs would not fit the scheduler's time limit. They live outside `configs/foundation_models/` so null controls are generated only for the canonical one-bin configs. PopT reduces time inside its encoder, so it has no binned variant.

DIVER supersubject features are extracted per subject (`foundation_feature_cache` `mode: per_subject_feature_concat`) and concatenated. DIVER attends across channels, so encoding all subjects together lets electrodes from different brains attend to each other; this mixed-subject mode scored well below per-subject encoding (e.g. volume level and Whisper embedding) while per-subject runs were unaffected.

The vendored DIVER-1 attention (`models/diver/DIVER-1/models/original_moirai_encoder.py`) applies attention dropout only in training mode, so frozen, eval-mode feature extraction is deterministic.

## Exact Linear Probe

`exact_linear_probe` fits a linear readout in closed form instead of by gradient descent, so a probe's score reflects the features rather than optimizer settings, epoch budget, or early stopping. Frozen foundation features have far more columns (electrodes × model width) than rows, so the fit works in sample space: per fold, features are standardized with training-row statistics, the `[train; val] × train` Gram matrix is built once per lag for all folds by reading feature blocks (one chunk at a time for chunk stores), and `K_train` is eigendecomposed. Regression uses kernel ridge; binary and multiclass tasks use L2 logistic regression on the exact coordinates `U·diag(√e)`, which is equivalent to L2 logistic regression on the standardized features. Logistic fits run on the probe's device with L-BFGS, preconditioned by the known coordinate scales (`TᵀT = diag(e)`) and warm started from the previous penalty, so weak penalties on separable training data stay cheap; there is no closed form for the logistic optimum. Each fold logs time spent on decomposition, penalty fits, penalty scoring, and weights. Test rows enter only through `Z_test · w`, never the fit or the penalty choice.

The penalty is chosen on the validation split from a log grid scaled by `trace(K_train)/n_train` (10^-4 to 10^4 by default), so one grid serves feature sets of any width; the model is fit on training rows only, matching how validation is used by the gradient-trained probe. The chosen solution is converted back to an ordinary linear layer on raw features, so checkpoints, metrics, saved predictions, and word-embedding metrics use the normal evaluation path. Gram decompositions are cached on the lag data and depend only on features and fold indices, so shuffled-target repetitions reuse them. The probe supports the `mse`, `bce_with_logits`, and `cross_entropy` losses; binary configs use `bce_with_logits` with `output_dim: 1`.

Every frozen-feature probe and the linear baseline use this probe, so the linear baseline and the foundation models differ only in their features. The linear baseline's features are one whole-window mean per electrode (`window_average_neural_data` with `num_average_samples: null`; `window_rms` for per-region volume level), matching the one time summary per window that foundation features get. The probe reads features directly from preprocessing rather than through a model forward pass, so any pooling must happen in preprocessing. Probe configs carry only `output_dim` (and DIVER's `coordinate_root`, which its data getter reads from the top-level model params).

## Early Stopping Metrics

Each task uses one early stopping (or, for the exact probe, penalty selection) metric across every model, so models on the same task are tuned toward the same target. Binary onset tasks (sentence onset, IU boundary) use `roc_auc`, the metric the paper reports, rather than F1, which depends on a 0.5 threshold. `main.py` validates that the metric is a configured loss or metric before any data loads, because the exact probe otherwise fails only after building features.

## Universal Brain Model In A Separate Environment

The Universal Brain Model package requires Python >= 3.12 and newer `mne`, `numpy` and `pandas` than this repository pins, so it is not a dependency of the benchmark. `models/universal_brain/integration.py` imports it inside the constructor; every other environment can still import the module, and the model runs in its own environment. Its configs are derived from the DIVER frozen-probe configs and change only the preprocessing entries, so the two models share the task, electrode selection, probe and training settings. Robust scaling is an explicit preprocessor step before `foundation_feature_cache` because the feature-cache batches (4 windows) are too small to estimate per-channel statistics. The released checkpoints were pretrained on the Podcast dataset (`Zada2025Podcast`), so Podcast scores of this model are not held-out scores; `models/universal_brain/README.md` records this.

## Universal Brain Model And DIVER-1.5 Use The Exact Linear Probe

The generated configs of `universal_brain` and `diver15` use `exact_linear_probe` as the downstream model. Their file names keep the feature modes apart: `supersubject.yml` sets `mode: normal` (one encoder pass over all electrodes), `persubject_concat.yml` sets `mode: per_subject_feature_concat`, and `subject<N>_full.yml` sets `mode: normal` for one subject. The DIVER-1.5 feature tensor (about 1.03 million features per window) does not fit one 80-GB GPU in the probe unless `chunked_preprocessing` is enabled with several chunks; the chunk count does not change the DIVER-1.5 result. For `universal_brain`, `universal_brain_robust_scale` computes its statistics per chunk, so the chunk count changes its input scaling. The DIVER-1.5 release (`models/diver15/release/`) is licensed for peer review only and is not tracked.

## Chunked Preprocessing For Large Runs

`DataParams.chunked_preprocessing` is an opt-in execution mode for lag datasets whose preprocessed tensors are too large to keep in memory. The default path still slices, preprocesses, and trains from a single in-memory tensor. When enabled, `RawNeuralDataset` computes the selected rows once per lag, preprocesses near-equal row chunks independently, writes temporary `.npz` files, and the training loop streams one chunk at a time through chunk-backed loaders.

Both modes produce one lag-data object with the same interface (`InMemoryLagData` or `PreprocessedChunkStore`: `targets`, `data_df`, `get_loader`, `cleanup`), and a single `train_decoding_model` consumes either. Only `prepare_lag` decides which to build, so training code is written once and cannot drift between the two modes. In-memory loaders shuffle with PyTorch's global random state and chunked loaders with an explicit per-fold seed, keeping each mode's batch order reproducible.

The chunk files are temporary run artifacts, not persistent caches. They are deleted in a `finally` block after each lag so failures do not leave normal runs pinned to stale preprocessing output. Preprocessors that need whole-lag statistics should keep this mode disabled because each chunk is preprocessed independently.

Slurm time limits are set per job rather than one 15 h limit for everything, because most jobs finish in under an hour and shorter requests are scheduled sooner. `job_time_limits.yaml` stores the worst observed hours per lag for each condition (pooling subjects 1-9), so lag-split and partial-subject submissions get proportionally shorter limits; a 1.5x margin covers node variance, and configs without measurements borrow a measured condition through `aliases` or fall back to `default_hours`. `adjustments` scale rates whose measurements are stale; DIVER supersubject runs get 3x because they were measured in `normal` mode and `per_subject_feature_concat` historically ran much longer.

Chunk files are written through temporary filenames and atomically moved into place only after a successful write, so partial `.npz` files from quota or I/O failures are tracked and removed. Cluster submissions through `submit.sh` override the chunk cache to a job-local temporary directory and install a shell cleanup trap, reducing shared scratch pressure when Slurm terminates a job before Python cleanup can finish.

DIVER volume-level lag sweeps can still create too much concurrent cache and scratch pressure when every lag batch is submitted independently. The dedicated Slurm helper submits those batches with `--dependency=singleton` and stable per-config job names, so each config advances through lag batches serially while different configs can still run in parallel.

DIVER volume-level configs use five temporary preprocessing chunks by default. This bounds peak memory while keeping each chunk large enough to avoid excessive disk-backed loader overhead; cluster submissions place these chunks in job-local temporary storage.

Brain Treebank foundation configs run one subject per job and use twenty temporary
preprocessing chunks. Their full frozen feature matrices can exceed host memory, and
there is no Brain Treebank supersubject condition that benefits from serializing the
subjects in one process.

## Neural-Only Training Loop

The shared training loop no longer runs auxiliary sklearn/Himalaya baseline estimators or baseline-only mode. Baseline model families that are implemented as registered torch models, such as `neural_conv_decoder` or `linear_model`, remain regular model configs. This keeps fold training, metrics, checkpoints, and streaming chunk support on one neural model path.

## Out-of-Fold Prediction Artifacts

Test-prediction persistence is opt-in because vector targets can materially increase result storage. Enabled runs write original-scale predictions, targets, stable sample identifiers, onsets, folds, and target-normalization statistics to one HDF5 artifact per run unit. This supports paired downstream tests without retaining training or validation predictions. LLM decoding logits are excluded because their vocabulary dimension would make these artifacts tens to hundreds of gigabytes per run.

Target-shuffling controls randomize training labels inside each fold while preserving validation and test labels. Zero-shot word folds use stable first-occurrence ordering so separate model processes can produce genuinely paired test partitions.

Repeated null controls are restricted to one lag per job and require target
shuffling, explicit model random initialization, or both. Each repetition uses a
derived seed and is the unit summarized in `null_summary.csv`. Foundation-model
random-init repetitions rerun feature extraction so they cannot reuse embeddings
from a previous initialization; shuffled-target-only repetitions reuse fixed
preprocessed neural features.

Foundation null-control configs are generated from the canonical BrainBERT,
DIVER, and PopT templates for both super-subject and individual-subject runs.
Random-init controls keep their template's lag sweep with one repetition, so they
line up with the trained results and run through `training_matrix.yaml` like any
other config (LLM pretraining and multiclass surprise are left out).
Shuffled-target controls use 100 repetitions; cluster submission splits -500, 0,
and 500 ms into separate jobs because a repeated-null job intentionally resolves
to exactly one lag.

## Prediction-Artifact Significance Tests

Paired significance analyses recompute registered scalar metrics over pooled out-of-fold predictions rather than treating fold scores as independent observations. Artifacts are joined strictly by stable sample ID and must agree on targets, onsets, task, and prediction shape at each compared lag.

The randomization null swaps paired predictions between two results. Contiguous onset-ordered event blocks can be swapped as units to preserve short-range target dependence, and best-lag tests reuse each swap mask across lags before reselecting both best lags. Best-lag analyses use one common sample population across all candidate results and lags so missing boundary samples cannot determine the winner.

Holm correction is the initial multiple-comparison policy. Baseline analyses correct across all result-by-lag hypotheses. Data-selected best-result analyses calculate the correction over every possible ordered result pair, then report the observed winner's contrasts. This controls familywise error without requiring the stronger joint multi-model exchangeability assumptions of a permutation max-statistic procedure.

## YAML Experiment Configuration

Experiments are primarily configured through YAML files in `configs/`. This makes benchmark runs reproducible, easy to generate in bulk, and comparable across models, tasks, subjects, regions, lags, folds, and training settings.

Interactive and library users may pass the same `ExperimentConfig` to
`run_benchmark`. The programmatic runner deliberately delegates to the shared
single-task path, performs the CLI's deterministic seeding, and returns a
`BenchmarkRun` containing artifact paths and normalized lag-result tables. This
keeps tutorials and downstream Python workflows from reimplementing timestamped
result discovery without creating a second training path.

`ModelSpec.random_init` supports checkpoint-architecture controls. Model construction and checkpoint loading happen normally, after which native PyTorch initialization hooks reset standard layers. Any parameter left unchanged receives a `normal(0, 0.02)` fallback, ensuring custom directly registered parameters are also replaced while remaining reproducible under the global PyTorch random seed.

Paper-result consolidation may use explicit model/task lag bounds under `cleaning.lag_bounds`. Filtering is performed before coverage validation and runnable-config generation so a deliberately narrower analysis range does not require rewriting source result CSVs.

## Input and Target Scaling

Every model sees inputs on a comparable scale without leaking test statistics. The exact linear probe z-scores each feature with the fold's training rows. BrainBERT and PopT receive STFTs z-scored within each window, as in their original preprocessing, and DIVER receives the raw signal in µV, the units it was pretrained on. The CNN baselines set `training_params.normalize_inputs: true`, which wraps the model in `InputStandardizer` with a per-electrode mean and std pooled over the fold's training rows and time samples. Brain Treebank high-gamma artifacts are stored in volts, with variance far below BatchNorm's epsilon, so unnormalized input would be shrunk to near zero by the CNN's first BatchNorm layer; the statistics are computed per fold so the dataset's units never matter.

Targets are not normalized (`normalize_targets: false` in every config). Z-scoring each embedding dimension changes cosine similarity, which selects the probe's penalty and is a reported metric, so every model is fit and scored in the raw target space.

## Evaluation Metrics Over The Whole Split

For rank metrics, averaging per-batch scores over batches is biased towards 0.5 at small batch sizes: ROC-AUC is computed within each batch only, and a batch holding one class scores 0.5. The foundation-model configs use `batch_size: 4`, and the CNN 32. `training_params.eval_metrics_over_full_split: true` scores the validation and test splits once, on the concatenated outputs, so the test ROC-AUC is the ROC-AUC of the test split and does not depend on batch size. It defaults to true; false selects per-batch averaging. Training-phase metrics remain per batch.
