# Meta UBM and DIVER-1.5 with the exact linear probe (December 2026)

Lag-level results of Meta UBM and DIVER-1.5 (pretrained and random init, supersubject and
per-subject concat, eight Podcast tasks) with `exact_linear_probe`. The setup, the summary table
and the known sub-01 scale issue are in `docs/exact-linear-probe-results.md`.

- `<model>/<weights>/<task>/<condition>/lag_performance.csv` and `config.yml`: one condition each.
  `<model>` is `universal_brain` or `diver15`; `<weights>` is `pretrained` or `random_init`;
  `<condition>` is `supersubject` or `persubject_concat`.
- `best_lag.csv`: best lag, fold mean and SEM over the 5 folds of every condition (64 rows).

These files are separate from the other folders of `benchmark-results/`, which hold the results
of `docs/baseline-results.md`.

Update (2026-12-28): the files under `diver15/random_init/` and
`universal_brain/random_init/volume_level/` were replaced. The first runs gave each preprocessing
chunk a different random encoder; the files now come from reruns with one random encoder for all
chunks. See "Random Init With Chunked Preprocessing (Fixed)" in
`docs/exact-linear-probe-results.md`.
