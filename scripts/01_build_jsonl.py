#!/usr/bin/env python3
"""
Endo_edge — build the Qwen instruction-tuning JSONL from GastroVision + HyperKvasir.

Both sources are single-label: one image carries one class. That class may name a
landmark OR a finding, never both. So for a finding image the landmark is UNKNOWN,
not absent -- `landmark: null, landmark_certain: false`. Training it as "no landmark"
would teach the model that a polyp implies no anatomy, which is the opposite of true.

Landmark set follows NCDD (arXiv 2412.01590): the 11 GastroVision classes treated as
in-distribution normal/anatomical, with the other 16 as out-of-distribution findings.

Usage:  python3 01_build_jsonl.py [--root $SCRATCH/Endo_edge]
"""

import argparse
import collections
import json
import pathlib
import random
import sys

IMG_EXT = {".jpg", ".jpeg", ".png"}

# ---------------------------------------------------------------- landmarks (11)
LANDMARKS = [
    "esophagus", "gej_zline", "stomach", "pylorus", "duodenal_bulb",
    "small_bowel_terminal_ileum", "cecum", "ileocecal_valve",
    "large_bowel_mucosa", "retroflex_rectum", "colon_diverticula",
]

U, L = "upper", "lower"


def lm(name, tract):
    return {"landmark": name, "landmark_certain": True, "tract": tract,
            "abnormality_present": False, "abnormality_type": None, "grade": None}


def ab(kind, tract=None, grade=None):
    """A finding. Landmark is unknown, not absent."""
    return {"landmark": None, "landmark_certain": False, "tract": tract,
            "abnormality_present": True, "abnormality_type": kind, "grade": grade}


def qual(tag):
    """Bowel-prep / view-quality class: no landmark claim, no finding claim."""
    return {"landmark": None, "landmark_certain": False, "tract": L,
            "abnormality_present": None, "abnormality_type": None,
            "grade": None, "image_quality": tag}


# ------------------------------------------------- GastroVision: 27 folder names
GASTROVISION = {
    # -- 11 in-distribution: normal + anatomical landmarks
    "normal esophagus":                                     lm("esophagus", U),
    "gastroesophageal_junction_normal z-line":              lm("gej_zline", U),
    "normal stomach":                                       lm("stomach", U),
    "pylorus":                                              lm("pylorus", U),
    "duodenal bulb":                                        lm("duodenal_bulb", U),
    "small bowel_terminal ileum":                           lm("small_bowel_terminal_ileum", L),
    "cecum":                                                lm("cecum", L),
    "ileocecal valve":                                      lm("ileocecal_valve", L),
    "normal mucosa and vascular pattern in the large bowel": lm("large_bowel_mucosa", L),
    "retroflex rectum":                                     lm("retroflex_rectum", L),
    "colon diverticula":                                    lm("colon_diverticula", L),
    # -- 16 out-of-distribution: pathology + therapeutic
    "colon polyps":                     ab("polyp", L),
    "gastric polyps":                   ab("polyp", U),
    "colorectal cancer":                ab("colorectal_cancer", L),
    "esophagitis":                      ab("esophagitis", U),
    "barrett's esophagus":              ab("barretts", U),
    "esophageal varices":               ab("esophageal_varices", U),
    "ulcer":                            ab("ulcer"),
    "erythema":                         ab("erythema"),
    "angiectasia":                      ab("angiectasia"),
    "blood in lumen":                   ab("blood_in_lumen"),
    "mucosal inflammation large bowel": ab("mucosal_inflammation", L),
    "dyed-lifted-polyps":               ab("therapeutic", L),
    "dyed-resection-margins":           ab("therapeutic", L),
    "resected polyps":                  ab("therapeutic", L),
    "resection margins":                ab("therapeutic", L),
    "accessory tools":                  {"landmark": None, "landmark_certain": False,
                                         "tract": None, "abnormality_present": None,
                                         "abnormality_type": "accessory_tools",
                                         "grade": None},
}

# --------------------------------------------------- HyperKvasir: 23 leaf folders
HYPERKVASIR = {
    # landmarks. retroflex-stomach folds into `stomach`: same organ, different view,
    # and GastroVision has no retroflex-stomach class to align it with.
    "z-line":           lm("gej_zline", U),
    "pylorus":          lm("pylorus", U),
    "retroflex-stomach": lm("stomach", U),
    "cecum":            lm("cecum", L),
    "ileum":            lm("small_bowel_terminal_ileum", L),
    "retroflex-rectum": lm("retroflex_rectum", L),
    # pathology
    "barretts":                       ab("barretts", U),
    "barretts-short-segment":         ab("barretts", U, "short-segment"),
    "esophagitis-a":                  ab("esophagitis", U, "a"),
    "esophagitis-b-d":                ab("esophagitis", U, "b-d"),
    "polyps":                         ab("polyp", L),
    "hemorrhoids":                    ab("hemorrhoids", L),
    "ulcerative-colitis-grade-0-1":   ab("ulcerative_colitis", L, "0-1"),
    "ulcerative-colitis-grade-1":     ab("ulcerative_colitis", L, "1"),
    "ulcerative-colitis-grade-1-2":   ab("ulcerative_colitis", L, "1-2"),
    "ulcerative-colitis-grade-2":     ab("ulcerative_colitis", L, "2"),
    "ulcerative-colitis-grade-2-3":   ab("ulcerative_colitis", L, "2-3"),
    "ulcerative-colitis-grade-3":     ab("ulcerative_colitis", L, "3"),
    # therapeutic
    "dyed-lifted-polyps":     ab("therapeutic", L),
    "dyed-resection-margins": ab("therapeutic", L),
    # view / prep quality
    "bbps-0-1":       qual("bbps-0-1"),
    "bbps-2-3":       qual("bbps-2-3"),
    "impacted-stool": qual("impacted-stool"),
}

PROMPT = (
    "Report the findings in this GI endoscopy image as JSON with keys: "
    "landmark, landmark_certain, tract, abnormality_present, abnormality_type, grade. "
    "Use null where the image does not establish a value."
)


def collect(root, table, source):
    """Walk a dataset tree, keying on each image's immediate parent folder."""
    rows, unmapped = [], collections.Counter()
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        key = p.parent.name.strip().lower()
        target = table.get(key)
        if target is None:
            unmapped[p.parent.name] += 1
            continue
        rows.append({
            "image": str(p),
            "source": source,
            "orig_class": p.parent.name,
            "messages": [
                {"role": "user", "content": f"<image>\n{PROMPT}"},
                {"role": "assistant",
                 "content": json.dumps(target, ensure_ascii=False, sort_keys=True)},
            ],
            "target": target,
        })
    return rows, unmapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import os
    root = pathlib.Path(args.root or os.path.join(
        os.environ.get("SCRATCH", "."), "Endo_edge"))
    data, out = root / "data", root / "jsonl"
    out.mkdir(parents=True, exist_ok=True)

    rows, unmapped = [], collections.Counter()
    for sub, table, name in (
        ("gastrovision", GASTROVISION, "gastrovision"),
        ("hyperkvasir", HYPERKVASIR, "hyperkvasir"),
    ):
        d = data / sub
        if not d.exists():
            print(f"!! missing {d} -- skipped", file=sys.stderr)
            continue
        r, u = collect(d, table, name)
        print(f"{name:<14} {len(r):>6} images")
        rows += r
        unmapped += u

    if not rows:
        sys.exit("no images found -- has 00_download.sh finished?")

    if unmapped:
        print("\nunmapped folders (check these before training):")
        for k, v in unmapped.most_common(30):
            print(f"  {v:>6}  {k}")

    # ---- report the unified distribution
    print(f"\n{'landmark':<32}{'n':>7}")
    lc = collections.Counter(r["target"]["landmark"] or "— unknown" for r in rows)
    for k, v in lc.most_common():
        print(f"  {k:<30}{v:>7}")

    print(f"\n{'abnormality_type':<32}{'n':>7}")
    ac = collections.Counter(r["target"]["abnormality_type"] or "— none" for r in rows)
    for k, v in ac.most_common():
        print(f"  {k:<30}{v:>7}")

    # ---- split. No patient IDs in either source, so this is a plain stratified
    # split; run perceptual-hash dedup FIRST or near-duplicates leak across it.
    random.Random(args.seed).shuffle(rows)
    by_class = collections.defaultdict(list)
    for r in rows:
        by_class[(r["source"], r["orig_class"])].append(r)
    train, val, test = [], [], []
    for group in by_class.values():
        n = len(group)
        n_test = max(1, round(n * 0.15)) if n >= 3 else 0
        n_val = max(1, round(n * 0.15)) if n >= 3 else 0
        test += group[:n_test]
        val += group[n_test:n_test + n_val]
        train += group[n_test + n_val:]

    for name, split in (("train", train), ("val", val), ("test", test)):
        f = out / f"{name}.jsonl"
        with f.open("w") as fh:
            for r in split:
                fh.write(json.dumps(
                    {k: r[k] for k in ("image", "source", "orig_class", "messages")},
                    ensure_ascii=False) + "\n")
        print(f"wrote {f}  ({len(split)} rows)")

    print("\nNOTE: SAGE is deliberately absent. It stays held out as the "
          "population-shift test set and must never enter train/val.")


if __name__ == "__main__":
    main()
