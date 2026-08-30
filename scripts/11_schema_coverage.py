#!/usr/bin/env python3
"""
Endo_edge -- which dataset actually establishes which schema key.

All six keys are present on every row by construction; that is not the same as
every dataset annotating all six. This walks the built JSONL and the raw
directory trees and reports, per source and per key:

  * how often the key is genuinely established by the source label
  * how often it is null because the source says nothing
  * where the value came from -- annotated, derived from the class name, or
    derived from the directory tree
  * what the raw trees carry that the current mapping discards

    python3 scripts/11_schema_coverage.py [--config configs/data.yaml]
"""

from __future__ import annotations

import argparse
import collections
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from endoedge import Config                                     # noqa: E402
from endoedge import records as records_mod                     # noqa: E402
from endoedge import schema                                     # noqa: E402
from endoedge.reporting import Reporter, default_log_path       # noqa: E402

SOURCES = ("gastrovision", "hyperkvasir", "limuc")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--log", default=None)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def key_state(target, key):
    """established | absent(null) -- and for booleans, the value itself."""
    v = target.get(key)
    if v is None:
        return "null"
    if isinstance(v, bool):
        return f"{str(v).lower()}"
    return "set"


def report_presence(rep, by_source):
    rep.section("KEY COVERAGE BY SOURCE")
    rep.write("  How often each key carries a value rather than null.")
    rep.write("  'null' means the source label establishes nothing, not that the")
    rep.write("  finding is absent -- the two are different and the schema keeps")
    rep.write("  them apart via landmark_certain / abnormality_present.")
    rep.write("")
    for key in schema.SCHEMA_KEYS:
        rows = []
        for src in SOURCES:
            recs = by_source.get(src, [])
            if not recs:
                continue
            c = collections.Counter(key_state(r.target, key) for r in recs)
            n = len(recs)
            nonnull = n - c.get("null", 0)
            rows.append([src, n, nonnull, f"{100.0 * nonnull / n:5.1f}%",
                         c.get("null", 0),
                         ", ".join(f"{k}={v}" for k, v in sorted(c.items()))])
        rep.write(f"  {key}")
        rep.table(rows, ["source", "images", "established", "pct", "null", "breakdown"])
        rep.write("")


def report_values(rep, by_source):
    rep.section("VALUE DOMAIN ACTUALLY USED, BY SOURCE")
    for key in ("landmark", "tract", "abnormality_type", "grade"):
        rep.write(f"  {key}")
        vals = collections.defaultdict(collections.Counter)
        for src in SOURCES:
            for r in by_source.get(src, []):
                v = r.target.get(key)
                if v is not None:
                    vals[v][src] += 1
        rows = [[v] + [c.get(s, 0) for s in SOURCES] + [sum(c.values())]
                for v, c in sorted(vals.items(), key=lambda kv: -sum(kv[1].values()))]
        rep.table(rows, [key, "GV", "HK", "LIMUC", "total"])
        rep.write("")


def report_class_map(rep, by_source):
    rep.section("SOURCE CLASS -> TARGET, PER DATASET")
    for src in SOURCES:
        recs = by_source.get(src, [])
        if not recs:
            continue
        rep.write(f"  {src}")
        seen = {}
        counts = collections.Counter()
        for r in recs:
            counts[r.orig_class] += 1
            seen.setdefault(r.orig_class, r.target)
        rows = []
        for cls, n in sorted(counts.items(), key=lambda kv: -kv[1]):
            t = seen[cls]
            rows.append([cls, n,
                         t["landmark"] or "-",
                         t["tract"] or "-",
                         {True: "yes", False: "no", None: "?"}[t["abnormality_present"]],
                         t["abnormality_type"] or "-",
                         t["grade"] or "-"])
        rep.table(rows, ["source class", "n", "landmark", "tract",
                         "abn?", "abnormality_type", "grade"])
        rep.write("")


def report_provenance(rep, by_source, root):
    rep.section("WHERE EACH VALUE COMES FROM")
    rep.write("""
  Nothing in this corpus is annotated key by key. Every dataset ships ONE label
  per image -- a class-folder name or a Mayo score -- and the six keys are
  derived from it by table lookup. What differs is how much of the schema a
  single source label can support.

    GastroVision   27 flat class folders. The class name alone gives landmark
                   OR abnormality_type, and the tract for the classes whose
                   anatomy is unambiguous. No grades anywhere.
    HyperKvasir    tract / group / class tree. The class gives the finding and,
                   uniquely, a severity band for oesophagitis and UC. The TRACT
                   is in the directory path for every image, independent of the
                   class table.
    LIMUC          Mayo 0-3 per image, adjudicated by three gastroenterologists.
                   Gives abnormality_present + type + grade, all lower tract by
                   construction. Never gives a landmark.
""".rstrip())

    # HyperKvasir: does the directory tract agree with the assigned tract?
    rep.write("")
    rep.write("  HyperKvasir cross-check -- directory tract vs. assigned tract:")
    agree = collections.Counter()
    for r in by_source.get("hyperkvasir", []):
        if "upper-gi-tract" in r.image:
            dir_tract = "upper"
        elif "lower-gi-tract" in r.image:
            dir_tract = "lower"
        else:
            dir_tract = None
        assigned = r.target.get("tract")
        if dir_tract is None:
            agree["no tract in path"] += 1
        elif assigned is None:
            agree[f"path={dir_tract}, assigned=null  (RECOVERABLE)"] += 1
        elif assigned == dir_tract:
            agree["agree"] += 1
        else:
            agree[f"CONFLICT path={dir_tract} assigned={assigned}"] += 1
    rep.counter(agree, headers=("outcome", "n", "share"))


def report_gaps(rep, by_source, root):
    rep.section("WHAT IS MISSING, AND WHETHER IT IS RECOVERABLE")

    # 1. tract nulls, by source and class
    rep.write("  1. tract = null")
    rows = []
    for src in SOURCES:
        nulls = [r for r in by_source.get(src, []) if r.target["tract"] is None]
        if nulls:
            byc = collections.Counter(r.orig_class for r in nulls)
            for cls, n in byc.most_common():
                rows.append([src, cls, n])
    rep.table(rows, ["source", "source class", "n"]) if rows else rep.write("     none")

    # 2. landmark coverage
    rep.write("")
    rep.write("  2. landmark = null (anatomy not established)")
    rows = []
    for src in SOURCES:
        recs = by_source.get(src, [])
        if not recs:
            continue
        n_null = sum(1 for r in recs if r.target["landmark"] is None)
        rows.append([src, len(recs), n_null, f"{100.0 * n_null / len(recs):5.1f}%"])
    rep.table(rows, ["source", "images", "landmark null", "pct"])

    # 3. grades
    rep.write("")
    rep.write("  3. grade coverage among graded finding types")
    gradeable = set(schema.GRADES)
    rows = []
    for src in SOURCES:
        for r_type in sorted(gradeable):
            recs = [r for r in by_source.get(src, [])
                    if r.target["abnormality_type"] == r_type]
            if not recs:
                continue
            graded = sum(1 for r in recs if r.target["grade"])
            rows.append([src, r_type, len(recs), graded,
                         f"{100.0 * graded / len(recs):5.1f}%"])
    rep.table(rows, ["source", "finding", "images", "graded", "pct"])

    # 4. metadata dropped by the builder
    rep.write("")
    rep.write("  4. metadata present on disk but NOT carried into the JSONL")
    limuc = pathlib.Path(root) / "data" / "limuc"
    official = {}
    for d, tag in ((limuc / "train_and_validation_sets", "train_val"),
                   (limuc / "test_set", "test")):
        if d.exists():
            for p in d.rglob("*"):
                if p.suffix.lower() in IMG_EXT and p.is_file():
                    official[p.name] = tag
    n_lim = len(by_source.get("limuc", []))
    matched = sum(1 for r in by_source.get("limuc", [])
                  if pathlib.Path(r.image).name in official)
    rep.bullet(f"LIMUC official author split: {len(official)} filenames on disk, "
               f"{matched}/{n_lim} JSONL rows matchable -- computed by "
               f"02_build_jsonl.py then dropped at write time")
    has_pat = sum(1 for r in by_source.get("limuc", []) if r.patient)
    rep.bullet(f"LIMUC patient ids: {has_pat}/{n_lim} carried through (kept)")
    for src in ("gastrovision", "hyperkvasir"):
        rep.bullet(f"{src} patient ids: none exist in the source")


def main() -> int:
    args = parse_args()
    cfg = Config.from_yaml(args.config) if args.config else Config()
    if args.root:
        cfg.data.root = args.root
    cfg.data.check_images_exist = False

    log_path = args.log or default_log_path(cfg.dir_for_logs(), "schema_coverage")
    with Reporter(log_path, echo=not args.quiet,
                  title="Endo_edge -- schema coverage by dataset") as rep:
        splits, _ = records_mod.load_all(cfg.data)
        allrecs = [r for recs in splits.values() for r in recs]
        by_source = collections.defaultdict(list)
        for r in allrecs:
            by_source[r.source].append(r)

        rep.section("CORPUS")
        rep.table([[s, len(by_source.get(s, []))] for s in SOURCES]
                  + [["TOTAL", len(allrecs)]], ["source", "images"])

        report_presence(rep, by_source)
        report_values(rep, by_source)
        report_provenance(rep, by_source, cfg.data.root)
        report_class_map(rep, by_source)
        report_gaps(rep, by_source, cfg.data.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
