#!/usr/bin/env bash
# HyperKvasir labeled images -- CC BY 4.0.
#
# NOTE: datasets.simula.no is firewalled from CSCS/Clariden (TCP connects, HTTP
# returns 000), so the official URL cannot be used from here. This pulls the
# SimulaMet-HOST HuggingFace mirror instead, whose zip is byte-identical to the
# official one: x-linked-size 3928814344 == Simula's content-length.
set -euo pipefail

DATA="${SCRATCH}/Endo_edge/data"
DEST="$DATA/hyperkvasir"
mkdir -p "$DEST"

echo "=== fetching hyper-kvasir-labeled-images.zip (3.93 GB) from HF mirror ==="
hf download SimulaMet-HOST/HyperKvasir \
    hyper-kvasir-labeled-images.zip \
    --repo-type dataset \
    --local-dir "$DEST"

ZIP="$DEST/hyper-kvasir-labeled-images.zip"
echo "--- verifying size ---"
SZ=$(stat -c%s "$ZIP")
if [ "$SZ" != "3928814344" ]; then
    echo "!! size mismatch: got $SZ, expected 3928814344" >&2
    exit 1
fi
echo "ok: $SZ bytes"

echo "--- unpacking ---"
unzip -q -o "$ZIP" -d "$DEST/"
rm -f "$ZIP"
rm -rf "$DEST/.cache"

echo
echo "=== done ==="
du -sh "$DATA"/*
find "$DEST" -type f \( -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.png' \) | wc -l \
    | xargs echo "hyperkvasir images:"
