#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

fetch() {
  local url=$1 dest=$2 sha=$3
  mkdir -p "$(dirname "$dest")"
  curl -fsSL "$url" -o "$dest"
  echo "$sha  $dest" | shasum -a 256 -c -
}

fetch https://raw.githubusercontent.com/Asimov-Chuang/DeepHalo/c2524ea5737e74985f11263c7c33d1dc438c4325/DeepHalo-Code/Model/FeatureBased.py \
  deephalo_upstream/DeepHalo-Code/Model/FeatureBased.py \
  fe8e05ae5349ad92dc80f36eb8b1aa8ef4455bea632b248a4c1b07905e47de6a

fetch https://raw.githubusercontent.com/micbalz/DirichletRegBoost/97f8a1e2c168afebd8af225ae6578e155fdaed9f/families/Dirichlet.R \
  specialized_baseline/upstream/Dirichlet.R \
  12f50836221a0924980d08335aa405df77991c8abed6a45bf3339df3f1008cf9
