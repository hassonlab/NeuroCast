#!/bin/bash
# Build the Python 3.12 environment for the Universal Brain Model and fetch everything a
# network-isolated compute node needs: the weights, MNE's fsaverage and the NLTK corpora.
# Run on a login node, from the repository root:
#   ENV_PREFIX=/path/to/env bash scripts/setup_universal_brain_env.sh
set -euo pipefail

ENV_PREFIX="${ENV_PREFIX:?set ENV_PREFIX to the environment folder}"
SIZES="${SIZES:-xtiny base}"
WEIGHTS_DIR="${WEIGHTS_DIR:-models/universal_brain/pretrained_model}"
SUBJECTS_DIR="${SUBJECTS_DIR:-$(dirname "$ENV_PREFIX")/mne_fsaverage}"
export SUBJECTS_DIR

if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    conda create --yes --prefix "$ENV_PREFIX" python=3.12 pip
fi
PY="$ENV_PREFIX/bin/python"

# The model's packages first: they fix torch, mne, numpy and pandas. The benchmark's
# own pins (mne==1.9.0, gensim==4.3.3, ...) conflict with them, so its dependencies
# are installed unpinned.
"$PY" -m pip install --no-cache-dir universal-brain
"$PY" -m pip install --no-cache-dir himalaya mup mne-bids einops jaxtyping gensim nltk \
    h5py tensorboard matplotlib scikit-learn transformers pytest pytest-mock

"$PY" -m nltk.downloader -d "$ENV_PREFIX/nltk_data" wordnet omw-1.4
mkdir -p "$SUBJECTS_DIR"
# OSF's file server answers intermittently (15-s read timeouts, HTTP 503), so retry.
for attempt in 1 2 3 4 5 6 7 8; do
    if "$PY" -c "import mne, os; print(mne.datasets.fetch_fsaverage(subjects_dir=os.environ['SUBJECTS_DIR'], verbose=False))"; then
        break
    fi
    [ "$attempt" -lt 8 ] || { echo "fsaverage download failed 8 times" >&2; exit 1; }
    sleep 30
done
for size in $SIZES; do
    "$PY" -c "from huggingface_hub import snapshot_download as d; print(d('facebook/universal-brain-$size', local_dir='$WEIGHTS_DIR/$size'))"
done

"$PY" -m pip list 2>/dev/null | grep -i -E "^(torch|mne|numpy|pandas|neuralset|neuraltrain|universal-brain|transformers) "
echo "SETUP_DONE SUBJECTS_DIR=$SUBJECTS_DIR"
