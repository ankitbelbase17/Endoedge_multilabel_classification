#!/usr/bin/env bash
# Endo_edge — download licence-clean, image-only, multi-landmark GI datasets.
# Both sources are CC BY 4.0: commercial use permitted with attribution.
set -euo pipefail

ROOT="${SCRATCH}/Endo_edge"
DATA="$ROOT/data"
mkdir -p "$DATA"

echo "=== 1/2  GastroVision  (CC BY 4.0 | 27 classes | 8,003 images) ==="
# HF mirror of the OSF release — ungated, verified 8,003 images across 27 class folders.
hf download prabhashj07/Gastrovision \
    --repo-type dataset \
    --local-dir "$DATA/gastrovision"

echo "=== 2/2  HyperKvasir labeled  (CC BY 4.0 | 23 classes | 10,662 images) ==="
mkdir -p "$DATA/hyperkvasir"
ZIP="$DATA/hyperkvasir/hyper-kvasir-labeled-images.zip"
wget -c -q --show-progress \
    -O "$ZIP" \
    https://datasets.simula.no/downloads/hyper-kvasir/hyper-kvasir-labeled-images.zip
echo "--- unpacking ---"
unzip -q -o "$ZIP" -d "$DATA/hyperkvasir/"
rm -f "$ZIP"

echo
echo "=== done ==="
du -sh "$DATA"/* 2>/dev/null || true
find "$DATA" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l | xargs echo "total images:"
