#!/usr/bin/env bash
# Fetch the EALPR dataset (Egyptian license plates) with a sparse checkout.
# Dataset: Youssef, Sayed & Ali, "A New Benchmark Dataset for Egyptian License
# Plate Detection and Recognition", ACIRS 2022. Public on GitHub; cite it if you
# use it. The dataset is not redistributed with this repository.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data
# Pinned commit: the split and every number in the README were measured on it.
DATASET_COMMIT="${EALPR_COMMIT:-668df5de5d44c6dfce4d7b57ca372b5cfb364caa}"
if [ ! -d data/EALPR ]; then
  git clone --filter=blob:none --sparse \
    https://github.com/ahmedramadan96/EALPR data/EALPR
  ( cd data/EALPR && git checkout "$DATASET_COMMIT" )
  ( cd data/EALPR && git sparse-checkout set \
      "EALPR- Plates dataset" \
      "EALPR Vechicles dataset" \
      "EALPR- LP characters dataset" )
fi
python3 scripts/prepare_data.py
python3 scripts/export_split_manifest.py
echo "data ready: data/index/{plates,vehicles,splits}.json"
echo "split pinned in results/split_manifest.json"
