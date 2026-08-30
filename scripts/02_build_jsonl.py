#!/usr/bin/env python3
"""
Endo_edge -- build the Qwen instruction-tuning JSONL from all three datasets.

Schema per image:
    landmark          one of 11 canonical names, or null
    landmark_certain  false when the source label does not establish anatomy
    tract             upper | lower | null
    abnormality_present  true | false | null
    abnormality_type  canonical finding name, or null
    grade             severity string where the source provides one, else null

GastroVision and HyperKvasir are single-label: an image names EITHER a landmark
OR a finding, never both. For a finding image the landmark is therefore UNKNOWN,
not absent -- encoded as landmark=null with landmark_certain=false. Training
those as "no landmark" would teach the model that a finding implies no anatomy.

Landmark vocabulary follows NCDD (arXiv 2412.01590) and NERO (arXiv 2506.15404):
the 11 GastroVision classes treated as in-distribution normal/anatomical, with
the remaining 16 as out-of-distribution findings.

LIMUC ships the same 11,276 images twice -- once grouped by patient, once in the
authors' official train/test split. Only the patient-grouped copy is walked, so
nothing is double counted; the official split is read from the other two
directories by filename and carried through as `official_split`.

Usage:
    python3 02_build_jsonl.py [--root $SCRATCH/Endo_edge] [--limuc-cap N]
"""

import argparse
import collections
import json
import os
import pathlib
import random
import re
import sys

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}

LANDMARKS = [
    "esophagus", "gej_zline", "stomach", "pylorus", "duodenal_bulb",
    "small_bowel_terminal_ileum", "cecum", "ileocecal_valve",
    "large_bowel_mucosa", "retroflex_rectum", "colon_diverticula",
]
U, L = "upper", "lower"


def base(landmark=None, certain=False, tract=None,
         present=None, kind=None, grade=None):
    return {"landmark": landmark, "landmark_certain": certain, "tract": tract,
            "abnormality_present": present, "abnormality_type": kind,
            "grade": grade}


def lm(name, tract):
    return base(landmark=name, certain=True, tract=tract, present=False)


def ab(kind, tract=None, grade=None):
    return base(tract=tract, present=True, kind=kind, grade=grade)


def normal(tract, grade=None):
    """Mucosa reads as normal, but the source does not say where."""
    return base(tract=tract, present=False, grade=grade)


def unknown(kind=None, tract=None):
    """Source establishes neither anatomy nor a definite finding."""
    return base(tract=tract, present=None, kind=kind)


GASTROVISION = {
    "normal esophagus":                                      lm("esophagus", U),
    "gastroesophageal_junction_normal z-line":               lm("gej_zline", U),
    "normal stomach":                                        lm("stomach", U),
    "pylorus":                                               lm("pylorus", U),
    "duodenal bulb":                                         lm("duodenal_bulb", U),
    "small bowel_terminal ileum":                            lm("small_bowel_terminal_ileum", L),
    "cecum":                                                 lm("cecum", L),
    "ileocecal valve":                                       lm("ileocecal_valve", L),
    "normal mucosa and vascular pattern in the large bowel": lm("large_bowel_mucosa", L),
    "retroflex rectum":                                      lm("retroflex_rectum", L),
    "colon diverticula":                                     lm("colon_diverticula", L),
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
    "accessory tools":                  unknown("accessory_tools"),
}

HYPERKVASIR = {
    # retroflex-stomach folds into `stomach`: same organ, different view, and
    # GastroVision has no retroflex-stomach class to align it with.
    "z-line":            lm("gej_zline", U),
    "pylorus":           lm("pylorus", U),
    "retroflex-stomach": lm("stomach", U),
    "cecum":             lm("cecum", L),
    "ileum":             lm("small_bowel_terminal_ileum", L),
    "retroflex-rectum":  lm("retroflex_rectum", L),
    "barretts":                     ab("barretts", U),
    "barretts-short-segment":       ab("barretts", U, "short-segment"),
    "esophagitis-a":                ab("esophagitis", U, "a"),
    "esophagitis-b-d":              ab("esophagitis", U, "b-d"),
    "polyps":                       ab("polyp", L),
    "hemorrhoids":                  ab("hemorrhoids", L),
    "ulcerative-colitis-grade-0-1": ab("ulcerative_colitis", L, "0-1"),
    "ulcerative-colitis-grade-1":   ab("ulcerative_colitis", L, "1"),
    "ulcerative-colitis-grade-1-2": ab("ulcerative_colitis", L, "1-2"),
    "ulcerative-colitis-grade-2":   ab("ulcerative_colitis", L, "2"),
    "ulcerative-colitis-grade-2-3": ab("ulcerative_colitis", L, "2-3"),
    "ulcerative-colitis-grade-3":   ab("ulcerative_colitis", L, "3"),
    "dyed-lifted-polyps":     ab("therapeutic", L),
    "dyed-resection-margins": ab("therapeutic", L),
    "bbps-0-1":       unknown(tract=L),
    "bbps-2-3":       unknown(tract=L),
    "impacted-stool": unknown(tract=L),
}

# LIMUC: Mayo 0 is endoscopic remission -- mucosa reads as normal, so it is a
# negative for the finding head rather than grade-0 colitis.
LIMUC_MAYO = {
    "mayo 0": normal(L),
    "mayo 1": ab("ulcerative_colitis", L, "1"),
    "mayo 2": ab("ulcerative_colitis", L, "2"),
    "mayo 3": ab("ulcerative_colitis", L, "3"),
}

PROMPT = ("Report the findings in this GI endoscopy image as JSON with keys: "
          "landmark, landmark_certain, tract, abnormality_present, "
          "abnormality_type, grade. Use null where the image does not "
          "establish a value.")


def row(path, source, orig, target, patient=None, official=None):
    r = {"image": str(path), "source": source, "orig_class": orig,
         "messages": [
             {"role": "user", "content": f"<image>\n{PROMPT}"},
             {"role": "assistant",
              "content": json.dumps(target, ensure_ascii=False, sort_keys=True)}],
         "target": target}
    if patient is not None:
        r["patient"] = patient
    if official is not None:
        r["official_split"] = official
    return r


def walk_folder_labeled(root, table, source):
    """Datasets where an image's immediate parent folder names its class."""
    rows, unmapped = [], collections.Counter()
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        target = table.get(p.parent.name.strip().lower())
        if target is None:
            unmapped[p.parent.name] += 1
            continue
        rows.append(row(p, source, p.parent.name, target))
    return rows, unmapped


def walk_limuc(root, cap=None, seed=0):
    """
    Walk only patient_based_classified_images/<patient>/<Mayo n>/*.
    The official split is recovered by filename from the sibling directories.
    """
    pb = root / "patient_based_classified_images"
    if not pb.exists():
        return [], collections.Counter(), {}

    official = {}
    for d, tag in ((root / "train_and_validation_sets", "train_val"),
                   (root / "test_set", "test")):
        if d.exists():
            for p in d.rglob("*"):
                if p.suffix.lower() in IMG_EXT and p.is_file():
                    official[p.name] = tag

    rows, unmapped = [], collections.Counter()
    for p in sorted(pb.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        mayo = p.parent.name.strip().lower()
        target = LIMUC_MAYO.get(mayo)
        if target is None:
            unmapped[f"limuc/{p.parent.name}"] += 1
            continue
        # patient id is the directory above the Mayo folder
        patient = p.parent.parent.name
        if not re.fullmatch(r"\d+", patient):
            patient = None
        rows.append(row(p, "limuc", p.parent.name, target,
                        patient=patient, official=official.get(p.name)))

    stats = {"unique": len(rows), "patients": len({r.get("patient") for r in rows}) - (1 if any(r.get("patient") is None for r in rows) else 0)}

    if cap and len(rows) > cap:
        # Subsample by PATIENT so a patient never straddles the cap boundary,
        # balanced across Mayo grades as far as the patient pool allows.
        by_grade = collections.defaultdict(list)
        for r in rows:
            by_grade[r["orig_class"]].append(r)
        per = max(1, cap // max(1, len(by_grade)))
        rng = random.Random(seed)
        kept = []
        for g, group in sorted(by_grade.items()):
            pats = sorted({r.get("patient") for r in group})
            rng.shuffle(pats)
            chosen, taken = set(), 0
            for pt in pats:
                if taken >= per:
                    break
                n = sum(1 for r in group if r.get("patient") == pt)
                chosen.add(pt)
                taken += n
            kept += [r for r in group if r.get("patient") in chosen]
        rows = kept
        stats["capped_to"] = len(rows)
    return rows, unmapped, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None)
    ap.add_argument("--limuc-cap", type=int, default=None,
                    help="subsample LIMUC to about N images, by patient")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = pathlib.Path(args.root or os.path.join(
        os.environ.get("SCRATCH", "."), "Endo_edge"))
    data, out = root / "data", root / "jsonl"
    out.mkdir(parents=True, exist_ok=True)

    rows, unmapped = [], collections.Counter()
    per_source = {}

    for sub, table, name in (("gastrovision", GASTROVISION, "gastrovision"),
                             ("hyperkvasir", HYPERKVASIR, "hyperkvasir")):
        d = data / sub
        if not d.exists():
            print(f"!! missing {d} -- skipped", file=sys.stderr)
            continue
        r, u = walk_folder_labeled(d, table, name)
        rows += r
        unmapped += u
        per_source[name] = len(r)

    ld = data / "limuc"
    if ld.exists():
        r, u, st = walk_limuc(ld, cap=args.limuc_cap, seed=args.seed)
        rows += r
        unmapped += u
        per_source["limuc"] = len(r)
        print(f"limuc: {st.get('unique')} unique images, "
              f"{st.get('patients')} patients"
              + (f", capped to {st['capped_to']}" if "capped_to" in st else ""))

    if not rows:
        sys.exit("no images found")

    print()
    for k, v in per_source.items():
        print(f"{k:<16}{v:>7} images")
    print(f"{'TOTAL':<16}{len(rows):>7}")

    if unmapped:
        print("\nunmapped folders:")
        for k, v in unmapped.most_common(30):
            print(f"  {v:>7}  {k}")

    def dist(field, label):
        c = collections.Counter(r["target"][field] or f"-- {label}" for r in rows)
        print(f"\n{field:<34}{'n':>8}")
        for k, v in c.most_common():
            print(f"  {k:<32}{v:>8}")

    dist("landmark", "unknown")
    dist("abnormality_type", "none")

    # ---- split: patient-disjoint where patient ids exist (LIMUC), stratified
    # by original class elsewhere. Dedup across sources is a separate step.
    rng = random.Random(args.seed)
    train, val, test = [], [], []

    limuc = [r for r in rows if r["source"] == "limuc"]
    other = [r for r in rows if r["source"] != "limuc"]

    if limuc:
        pats = sorted({r.get("patient") for r in limuc if r.get("patient")})
        rng.shuffle(pats)
        n = len(pats)
        te = set(pats[:round(n * .15)])
        va = set(pats[round(n * .15):round(n * .30)])
        for r in limuc:
            p = r.get("patient")
            (test if p in te else val if p in va else train).append(r)

    by_class = collections.defaultdict(list)
    for r in other:
        by_class[(r["source"], r["orig_class"])].append(r)
    for group in by_class.values():
        rng.shuffle(group)
        n = len(group)
        k = round(n * .15) if n >= 3 else 0
        test += group[:k]
        val += group[k:2 * k]
        train += group[2 * k:]

    keys = ("image", "source", "orig_class", "messages")
    print()
    for name, split in (("train", train), ("val", val), ("test", test)):
        f = out / f"{name}.jsonl"
        with f.open("w") as fh:
            for r in split:
                d = {k: r[k] for k in keys}
                if r.get("patient"):
                    d["patient"] = r["patient"]
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"wrote {f.name:<12}{len(split):>7} rows")

    lp = {r.get("patient") for r in train if r["source"] == "limuc"}
    lt = {r.get("patient") for r in test if r["source"] == "limuc"}
    print(f"\nLIMUC patient overlap train/test: {len(lp & lt)} (must be 0)")
    print("SAGE is absent by design -- it is the held-out population-shift test set.")


if __name__ == "__main__":
    main()
