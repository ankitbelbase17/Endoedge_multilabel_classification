#!/usr/bin/env python3
"""Per-image key-presence table for the v2 nine-key schema.

One row per image across all three corpora. For each of the nine schema keys a
yes/no column says whether that image's target carries a value (non-null), plus
the value itself so the file is usable on its own.

Note: `landmark_certain` and `instrument_present` are booleans that are never
null, so their has_* column is always "yes"; read their val_* column instead.
"""
from __future__ import annotations
import csv, json, os, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = "/iopsstor/scratch/cscs/dthapa/EndoEdge"
STALE = ("/iopsstor/scratch/cscs/dbartaula/Endo_edge",
         "/capstor/scratch/cscs/dbartaula/Endo_edge")

KEYS = ("abnormality_present", "abnormality_type", "grade", "instrument_present",
        "landmark", "landmark_certain", "prep_quality", "procedure", "tract")

PROC = {"hyperkvasir/dyed-lifted-polyps": "dyed_lifted_polyp",
        "gastrovision/Dyed-lifted-polyps": "dyed_lifted_polyp",
        "hyperkvasir/dyed-resection-margins": "dyed_resection_margin",
        "gastrovision/Dyed-resection-margins": "dyed_resection_margin",
        "gastrovision/Resected polyps": "resected_polyp",
        "gastrovision/Resection margins": "resection_margin"}
PREP = {"hyperkvasir/bbps-0-1": "inadequate",
        "hyperkvasir/bbps-2-3": "adequate",
        "hyperkvasir/impacted-stool": "impacted_stool"}


def repath(p: str) -> str:
    for s in STALE:
        if p.startswith(s):
            return ROOT + p[len(s):]
    return p


def to_v2(cls_key: str, t: dict) -> dict:
    """Apply the five v2 fixes to a v1 target."""
    n = dict(t)
    n["prep_quality"] = PREP.get(cls_key)
    n["instrument_present"] = False
    n["procedure"] = None
    if n["abnormality_type"] == "accessory_tools":
        n["abnormality_type"] = None
        n["instrument_present"] = True
    if n["abnormality_type"] == "therapeutic":
        n["abnormality_type"] = None
        n["procedure"] = PROC[cls_key]          # abnormality_present kept as-is
    if cls_key == "hyperkvasir/retroflex-stomach":
        n["landmark"] = "retroflex_stomach"
    if cls_key == "hyperkvasir/barretts":
        n["grade"] = "long-segment"
    return {k: n[k] for k in KEYS}


def cell(v) -> str:
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def main(out_path: str) -> None:
    rows = []
    for split in ("train", "val", "test"):
        with open(f"{ROOT}/jsonl/{split}.jsonl") as f:
            for line in f:
                r = json.loads(line)
                key = f"{r['source']}/{r['orig_class']}"
                t = to_v2(key, json.loads(r["messages"][1]["content"]))
                rows.append((split, r, t))

    paths = [repath(r["image"]) for _, r, _ in rows]
    with ThreadPoolExecutor(max_workers=64) as ex:
        exists = list(ex.map(os.path.exists, paths))

    header = (["image_path", "source", "orig_class", "split", "patient",
               "n_keys_present"]
              + [f"has_{k}" for k in KEYS]
              + [f"val_{k}" for k in KEYS]
              + ["image_exists"])

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for (split, r, t), p, ok in zip(rows, paths, exists):
            has = ["yes" if t[k] is not None else "no" for k in KEYS]
            w.writerow([p, r["source"], r["orig_class"], split, r.get("patient", "")]
                       + [sum(v == "yes" for v in has)]
                       + has
                       + [cell(t[k]) for k in KEYS]
                       + ["yes" if ok else "NO"])

    missing = exists.count(False)
    print(f"wrote {out_path}")
    print(f"  rows: {len(rows)}   columns: {len(header)}")
    print(f"  images missing on disk: {missing}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/reports/schema_key_presence.csv")
