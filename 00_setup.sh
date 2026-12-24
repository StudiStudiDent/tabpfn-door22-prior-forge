#!/usr/bin/env bash
# Reproducible setup: venv, deps, pinned nanoTabPFN checkout, official prior dump (~1 GB, only needed to retrain M0).
# SKIP_DUMP=1 ./00_setup.sh   skips the download (enough for evaluation with the committed weights).
set -euo pipefail
cd "$(dirname "$0")"

NANO_COMMIT=6071eec58a1a3225854480125001d5a62e279f6d

python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt

if [ ! -d vendor/nanoTabPFN ]; then
  git clone https://github.com/automl/nanoTabPFN vendor/nanoTabPFN
fi
git -C vendor/nanoTabPFN checkout -q "$NANO_COMMIT"

mkdir -p data
if [ -z "${SKIP_DUMP:-}" ] && [ ! -f data/300k_150x5_2.h5 ]; then
  curl -L -o data/300k_150x5_2.h5 \
    "https://ndownloader.figshare.com/files/58932628?private_link=63fc1ada93e42e388e63"
fi
echo "setup done"
