#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=15:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# Run main.py in the Universal Brain Model environment (Python 3.12), offline.
# Usage: UBM_ENV=/path/to/env sbatch submit_universal_brain.sh main.py --config <yml> [overrides]
# The environment comes from scripts/setup_universal_brain_env.sh, which also fetches
# the weights and MNE's fsaverage; compute nodes have no network.
set -euo pipefail

UBM_ENV="${UBM_ENV:?set UBM_ENV to the environment built by scripts/setup_universal_brain_env.sh}"
export SUBJECTS_DIR="${SUBJECTS_DIR:-$(dirname "$UBM_ENV")/mne_fsaverage}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
[ -x "$UBM_ENV/bin/python" ] || { echo "no python in $UBM_ENV" >&2; exit 1; }
[ -f "$SUBJECTS_DIR/fsaverage/mri/aparc+aseg.mgz" ] || { echo "no fsaverage in $SUBJECTS_DIR" >&2; exit 1; }

CHUNK_CACHE_PARENT="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}"
CHUNK_CACHE_DIR="$(mktemp -d "${CHUNK_CACHE_PARENT%/}/podcast-chunks-${SLURM_JOB_ID:-$$}.XXXXXX")"
trap 'rm -rf "$CHUNK_CACHE_DIR"' EXIT

echo "Node: $HOSTNAME  Start: $(date)  Args: $*"
start=$(date +%s)
"$UBM_ENV/bin/python" "$@" --task_config.data_params.chunked_preprocessing.cache_dir="$CHUNK_CACHE_DIR"
echo "End: $(date)  Elapsed: $(( $(date +%s) - start )) s"
