#!/usr/bin/env bash
# LIMUC -- CC BY 4.0 (verified via Zenodo API). 11,276 images, 564 patients.
# Mayo endoscopic score 0-3. The patient_based archive is the one that matters:
# it is the ONLY dataset in Endo_edge with patient IDs, so it is the only one
# that can be split without leakage.
set -euo pipefail
D="${SCRATCH}/Endo_edge/data/limuc"; mkdir -p "$D"
B=https://zenodo.org/records/5827695/files
for f in patient_based_classified_images.zip train_and_validation_sets.zip test_set.zip; do
  echo "--- $f"
  wget -c -q --show-progress -O "$D/$f" "$B/$f?download=1"
done
for f in "$D"/*.zip; do echo "unzip $f"; unzip -q -o "$f" -d "$D/"; done
rm -f "$D"/*.zip
find "$D" -type f \( -iname "*.jpg" -o -iname "*.png" -o -iname "*.bmp" \) | wc -l | xargs echo "limuc images:"
du -sh "$D"
