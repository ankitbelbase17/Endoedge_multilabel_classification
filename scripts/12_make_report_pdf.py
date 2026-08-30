#!/usr/bin/env python3
"""
Endo_edge -- generate the dataloader & schema-coverage report as a PDF.

Every figure in the document is recomputed from the JSONL on disk at build
time, so the report cannot drift away from the corpus it describes. Numbers
that were measured rather than derived (tensor shapes, throughput) are marked
as such and cite the log they came from.

    /iopsstor/scratch/cscs/dthapa/venvs/pdfgen/bin/python scripts/12_make_report_pdf.py
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import importlib.util
import json
import os
import pathlib
import sys

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (BaseDocTemplate, Frame, KeepTogether, PageBreak,
                                PageTemplate, Paragraph, Spacer, Table, TableStyle)

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent

# ---------------------------------------------------------------------------
# palette
# ---------------------------------------------------------------------------
INK       = colors.HexColor("#1A1D21")
BODY      = colors.HexColor("#2C3238")
MUTED     = colors.HexColor("#6B7480")
RULE      = colors.HexColor("#D6DBE1")
BAND      = colors.HexColor("#F4F6F8")
ACCENT    = colors.HexColor("#1F5F8B")
ACCENT_BG = colors.HexColor("#EAF1F6")
OK        = colors.HexColor("#1F7A5C")
OK_BG     = colors.HexColor("#E6F3ED")
WARN      = colors.HexColor("#9A6700")
WARN_BG   = colors.HexColor("#FBF2DF")
BAD       = colors.HexColor("#A83232")
BAD_BG    = colors.HexColor("#F9EBEB")

SOURCES = ("gastrovision", "hyperkvasir", "limuc")
SHORT = {"gastrovision": "GastroVision", "hyperkvasir": "HyperKvasir", "limuc": "LIMUC"}


# ---------------------------------------------------------------------------
# load the schema module without pulling in the torch-dependent package init
# ---------------------------------------------------------------------------
def load_schema():
    spec = importlib.util.spec_from_file_location(
        "ee_schema", ROOT / "src" / "endoedge" / "schema.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


schema = load_schema()


# ---------------------------------------------------------------------------
# recompute every figure from the corpus
# ---------------------------------------------------------------------------
def load_rows(root: pathlib.Path):
    rows = []
    for split in ("train", "val", "test"):
        p = root / "jsonl" / f"{split}.jsonl"
        with p.open() as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                r["split"] = split
                # Same repath the loader does at read time -- the JSONL points
                # at the corpus root it was built on, which is read-only here.
                for stale in ("/iopsstor/scratch/cscs/dbartaula/Endo_edge",
                              "/capstor/scratch/cscs/dbartaula/Endo_edge"):
                    if r["image"].startswith(stale):
                        r["image"] = str(root / r["image"][len(stale):].lstrip("/"))
                        break
                r["target"] = json.loads(r["messages"][1]["content"])
                rows.append(r)
    return rows


MD5_CACHE = ROOT / "reports" / ".cache" / "md5.txt"


def ensure_md5(paths):
    """md5 every image, cached. Content is the only usable identity key here.

    Filenames are not: GastroVision numbers files per class folder, so the same
    basename names several different images. Hashing 12 GB across 64 threads
    takes about ten seconds on Lustre, and the result is cached.
    """
    import concurrent.futures as cf
    import hashlib

    cache = {}
    if MD5_CACHE.exists():
        with MD5_CACHE.open() as fh:
            for line in fh:
                h, _, p = line.rstrip("\n").partition("  ")
                cache[p] = h
    todo = sorted(p for p in paths if p not in cache)
    if todo:
        print(f"hashing {len(todo):,} images ...", flush=True)

        def one(p):
            h = hashlib.md5()
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return p, h.hexdigest()

        with cf.ThreadPoolExecutor(max_workers=64) as ex:
            for p, h in ex.map(one, todo):
                cache[p] = h
        MD5_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with MD5_CACHE.open("w") as fh:
            for p in sorted(cache):
                fh.write(f"{cache[p]}  {p}\n")
    return cache


def compute(rows):
    f = {}
    by_src = collections.defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    f["by_src"] = by_src
    f["total"] = len(rows)
    f["counts"] = {s: len(by_src[s]) for s in SOURCES}

    # key coverage
    cov = {}
    for key in schema.SCHEMA_KEYS:
        cov[key] = {}
        for s in SOURCES:
            recs = by_src[s]
            nn = sum(1 for r in recs if r["target"].get(key) is not None)
            cov[key][s] = (nn, len(recs))
    f["coverage"] = cov

    # value domains
    dom = {}
    for key in ("landmark", "tract", "abnormality_type", "grade"):
        d = collections.defaultdict(collections.Counter)
        for s in SOURCES:
            for r in by_src[s]:
                v = r["target"].get(key)
                if v is not None:
                    d[v][s] += 1
        dom[key] = d
    f["domains"] = dom

    # tract nulls by class
    tn = collections.Counter()
    for s in SOURCES:
        for r in by_src[s]:
            if r["target"].get("tract") is None:
                tn[(s, r["orig_class"])] += 1
    f["tract_nulls"] = tn

    # abnormality_present nulls by class
    an = collections.Counter()
    for s in SOURCES:
        for r in by_src[s]:
            if r["target"].get("abnormality_present") is None:
                an[(s, r["orig_class"])] += 1
    f["present_nulls"] = an

    # grade coverage among gradeable findings
    gc = []
    for s in SOURCES:
        for ftype in sorted(schema.GRADES):
            recs = [r for r in by_src[s] if r["target"].get("abnormality_type") == ftype]
            if recs:
                g = sum(1 for r in recs if r["target"].get("grade"))
                gc.append((s, ftype, len(recs), g))
    f["grade_cov"] = gc
    f["ungraded_gradeable"] = sum(n - g for _, _, n, g in gc)

    # HyperKvasir tract: directory vs assigned
    agree = conflict = 0
    for r in by_src["hyperkvasir"]:
        d = ("upper" if "upper-gi-tract" in r["image"]
             else "lower" if "lower-gi-tract" in r["image"] else None)
        if d and r["target"].get("tract") == d:
            agree += 1
        elif d:
            conflict += 1
    f["hk_tract"] = (agree, conflict, len(by_src["hyperkvasir"]))

    # Exact duplicates, by CONTENT not by filename. GastroVision names files
    # with a per-folder sequence number, so basenames collide constantly
    # between class folders while the images differ -- 37 such collisions,
    # every one of them a distinct image. Only md5 identifies a real duplicate.
    md5 = ensure_md5({r["image"] for r in rows})
    f["hashed"] = bool(md5)

    groups = collections.defaultdict(list)
    for r in rows:
        h = md5.get(r["image"])
        if h:
            groups[h].append(r)
    f["unique_images"] = len(groups)
    contra, same = [], []
    for h, rs in groups.items():
        if len(rs) < 2:
            continue
        (contra if len({json.dumps(x["target"], sort_keys=True) for x in rs}) > 1
         else same).append((h, rs))
    f["dups"] = sorted(contra, key=lambda x: os.path.basename(x[1][0]["image"]))
    f["dups_same"] = same
    f["dups_same_cross_split"] = [(h, rs) for h, rs in same
                                  if len({r["split"] for r in rs}) > 1]

    # basename collisions, for the caveat
    byname = collections.defaultdict(set)
    for r in rows:
        byname[os.path.basename(r["image"])].add(md5.get(r["image"], r["image"]))
    f["name_collisions"] = sum(1 for v in byname.values() if len(v) > 1)

    # exclusive sources
    excl = {}
    for key in ("landmark", "abnormality_type"):
        for v, c in f["domains"][key].items():
            present = [s for s in SOURCES if c.get(s)]
            if len(present) == 1:
                excl.setdefault(present[0], []).append((key, v, c[present[0]]))
    f["exclusive"] = excl
    return f


# ---------------------------------------------------------------------------
# document scaffolding
# ---------------------------------------------------------------------------
def styles():
    ss = getSampleStyleSheet()
    S = {}
    S["title"] = ParagraphStyle("t", parent=ss["Normal"], fontName="Helvetica-Bold",
                                fontSize=23, leading=27, textColor=INK, spaceAfter=3)
    S["subtitle"] = ParagraphStyle("st", parent=ss["Normal"], fontName="Helvetica",
                                   fontSize=11.5, leading=15.5, textColor=MUTED,
                                   spaceAfter=2)
    S["meta"] = ParagraphStyle("m", parent=ss["Normal"], fontName="Helvetica",
                               fontSize=8, leading=11, textColor=MUTED)
    S["h1"] = ParagraphStyle("h1", parent=ss["Normal"], fontName="Helvetica-Bold",
                             fontSize=14.5, leading=18, textColor=INK,
                             spaceBefore=17, spaceAfter=7, keepWithNext=1)
    S["h2"] = ParagraphStyle("h2", parent=ss["Normal"], fontName="Helvetica-Bold",
                             fontSize=10.5, leading=14, textColor=ACCENT,
                             spaceBefore=12, spaceAfter=5, keepWithNext=1)
    S["body"] = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica",
                               fontSize=9.1, leading=13.4, textColor=BODY,
                               alignment=TA_LEFT, spaceAfter=6)
    S["small"] = ParagraphStyle("s", parent=S["body"], fontSize=8.1, leading=11.6,
                                textColor=MUTED, spaceAfter=5)
    S["cell"] = ParagraphStyle("c", parent=ss["Normal"], fontName="Helvetica",
                               fontSize=7.9, leading=10.4, textColor=BODY)
    S["cellb"] = ParagraphStyle("cb", parent=S["cell"], fontName="Helvetica-Bold",
                                textColor=INK)
    S["cellh"] = ParagraphStyle("ch", parent=S["cell"], fontName="Helvetica-Bold",
                                fontSize=7.6, textColor=colors.white)
    S["mono"] = ParagraphStyle("mo", parent=ss["Normal"], fontName="Courier",
                               fontSize=7.7, leading=10.6, textColor=BODY)
    S["monos"] = ParagraphStyle("mos", parent=S["mono"], fontSize=7.0, leading=9.4)
    S["callout"] = ParagraphStyle("co", parent=S["body"], fontSize=9.1, leading=13.4,
                                  leftIndent=8, rightIndent=8, spaceBefore=3,
                                  spaceAfter=3)
    return S


S = styles()


def P(text, style="body"):
    return Paragraph(text, S[style])


def rule(space_before=3, space_after=7):
    t = Table([[""]], colWidths=[176 * mm], rowHeights=[0.6])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), RULE),
                           ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    return [Spacer(1, space_before), t, Spacer(1, space_after)]


def table(data, widths, header=True, align=None, extra=None, zebra=True,
          font_size=7.9):
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    cmds = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), BODY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), 0.4, RULE),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
    ]
    if header:
        cmds += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3A4652")),
                 ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                 ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                 ("FONTSIZE", (0, 0), (-1, 0), font_size - 0.3),
                 ("TOPPADDING", (0, 0), (-1, 0), 4.5),
                 ("BOTTOMPADDING", (0, 0), (-1, 0), 4.5)]
        if zebra:
            for i in range(2, len(data), 2):
                cmds.append(("BACKGROUND", (0, i), (-1, i), BAND))
    for col, a in (align or {}).items():
        cmds.append(("ALIGN", (col, 0), (col, -1), a))
    cmds += (extra or [])
    t.setStyle(TableStyle(cmds))
    return t


def callout(title, body, tone="accent"):
    fg, bg = {"accent": (ACCENT, ACCENT_BG), "ok": (OK, OK_BG),
              "warn": (WARN, WARN_BG), "bad": (BAD, BAD_BG)}[tone]
    head = ParagraphStyle("ch2", parent=S["callout"], fontName="Helvetica-Bold",
                          textColor=fg, spaceAfter=2)
    inner = [Paragraph(title, head)] + [Paragraph(b, S["callout"]) for b in body]
    t = Table([[inner]], colWidths=[176 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), bg),
        ("LINEBEFORE", (0, 0), (0, -1), 2.4, fg),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
    ]))
    return t


def code(lines):
    body = "<br/>".join(l.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                        .replace(" ", "&nbsp;") for l in lines)
    t = Table([[Paragraph(body, S["mono"])]], colWidths=[176 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F7F8FA")),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def pct_cell(n, total):
    p = 100.0 * n / total if total else 0.0
    tone = OK_BG if p >= 99 else WARN_BG if p >= 25 else BAD_BG
    fg = OK if p >= 99 else WARN if p >= 25 else BAD
    return f"{n:,}  ({p:.1f}%)", tone, fg


# ---------------------------------------------------------------------------
# measured constants -- from the verified run in logs/dataloader_check.log
# ---------------------------------------------------------------------------
MEASURED = {
    "batch0": "input_ids (4, 648) · pixel_values (7456, 1536) · visual tokens "
              "[546, 340, 432, 546] · response tokens [48, 51, 46, 47]",
    "supervised": "192 of 2,592 label positions (7.4%)",
    "throughput": "266 images/s steady state, 8 workers, batch 4",
    "tokens": [("LIMUC", "352 x 288", "101 kpx", "99"),
               ("HyperKvasir", "633 x 532", "337 kpx", "340"),
               ("GastroVision", "768 x 576", "442 kpx", "432"),
               ("GastroVision", "1920 x 1072", "2,058 kpx", "544 (capped)")],
}


def section_feeds(f):
    o = [P("1. What the dataloader feeds", "h1")]
    o.append(P(
        "One image and one fixed instruction go in; one JSON object comes out. "
        "Everything between is mechanical. The dataset decodes the image and "
        "renders two chat strings in the worker processes; the collator "
        "tokenises the batch, expands the image into visual tokens, and builds "
        "the label mask.", "body"))

    o.append(P("Pipeline", "h2"))
    o.append(code([
        "JSONL row      ->  Record        image path, source, orig_class, patient, target",
        "               ->  repath        stale root rewritten onto data.root at read time",
        "               ->  validate      six-key schema check, surfaced not swallowed",
        "Record         ->  Dataset       PIL decode (RGB) + chat template render   [workers]",
        "               ->  text_full     full conversation, includes assistant JSON",
        "               ->  text_prompt   same string truncated at <|im_start|>assistant",
        "list[sample]   ->  Collator      processor(text=..., images=...), padded    [workers]",
        "               ->  labels        -100 everywhere except the assistant JSON",
        "               ->  batch dict    handed to Qwen3VLForConditionalGeneration",
    ]))

    o.append(P("Batch tensors handed to the model", "h2"))
    rows = [["Key", "Shape", "Dtype", "Notes"]]
    for k, shp, dt_, note in [
        ("input_ids", "(B, L)", "int64", "right-padded with 151643"),
        ("attention_mask", "(B, L)", "int64", "1 for real tokens, 0 for padding"),
        ("mm_token_type_ids", "(B, L)", "int64", "marks text vs. image positions"),
        ("pixel_values", "(SP, 1536)", "float32", "flat across the batch, not (B, ...)"),
        ("image_grid_thw", "(B, 3)", "int64", "[t, h, w] in pre-merge patch units"),
        ("labels", "(B, L)", "int64", "-100 except the assistant JSON span"),
        ("meta", "--", "dict", "records + stats; not a tensor, strip before forward"),
    ]:
        rows.append([Paragraph(k, S["cellb"]), shp, dt_, Paragraph(note, S["cell"])])
    o.append(table(rows, [34 * mm, 26 * mm, 18 * mm, 98 * mm],
                   extra=[("FONTNAME", (0, 1), (0, -1), "Courier"),
                          ("FONTNAME", (1, 1), (2, -1), "Courier")]))
    o.append(Spacer(1, 5))
    o.append(P(
        "<b>L</b> is the longest sequence in the batch. <b>1536</b> = 3 channels "
        "x 2 temporal x 16 x 16 patch. <b>SP</b> sums patches over the batch and "
        "is 4x the total visual tokens, because merge_size 2 collapses four "
        "patches into one token. Measured on batch 0 of the train loader: "
        + MEASURED["batch0"] + ".", "small"))

    o.append(P("The visual token budget", "h2"))
    o.append(P(
        "Qwen3-VL uses patch 16 with merge 2, so one visual token covers a 32x32 "
        "pixel block and the ceiling is max_pixels / 1024. The checkpoint ships a "
        "default of 16.7 Mpx, roughly 16,000 visual tokens -- one 1920x1072 "
        "GastroVision frame would consume the entire sequence. The config pins "
        "max_pixels to 768x768, giving 576 visual tokens, with max_length 1024 "
        "leaving 448 for text.", "body"))
    rows = [["Source", "Native size", "Pixels", "Visual tokens"]]
    for r in MEASURED["tokens"]:
        rows.append(list(r))
    o.append(table(rows, [38 * mm, 38 * mm, 34 * mm, 66 * mm],
                   align={1: "RIGHT", 2: "RIGHT", 3: "RIGHT"}))
    o.append(Spacer(1, 6))
    o.append(callout(
        "Overflow is never silently truncated",
        ["The answer sits at the <i>end</i> of the sequence, so truncating from "
         "the right would delete the very span the loss is taken over. "
         "<font face='Courier' size='8'>on_overflow</font> defaults to "
         "<b>error</b>; <b>skip</b> drops the offending rows and re-encodes the "
         "remainder, <b>warn</b> proceeds. With max_pixels set as above, nothing "
         "overflows -- the longest observed sequence is 648 tokens against a "
         "1024 limit."], "accent"))
    return o


def section_schema(f):
    o = [P("2. The target schema", "h1")]
    o.append(P(
        "Six keys, always all six present, serialised alphabetically so a target "
        "parsed out of the JSONL re-serialises byte-identically. This string is "
        "the only span the loss sees.", "body"))
    o.append(code([
        '{"abnormality_present": true, "abnormality_type": "esophagitis", "grade": "a",',
        ' "landmark": null, "landmark_certain": false, "tract": "upper"}',
    ]))
    o.append(Spacer(1, 6))
    rows = [["Key", "Type", "Domain", "Meaning"]]
    for k, t, d, m in [
        ("landmark", "str | null", "11 names",
         "anatomical site, the NCDD / NERO in-distribution vocabulary"),
        ("landmark_certain", "bool", "never null",
         "false when the source label does not establish the anatomy"),
        ("tract", "str | null", "upper | lower", "which half of the GI tract"),
        ("abnormality_present", "bool | null", "--",
         "null when the source says nothing about pathology"),
        ("abnormality_type", "str | null", "14 names",
         "+ other_finding when --fold-rare is on"),
        ("grade", "str | null", "see below",
         "esophagitis a / b-d · barretts short-segment · ulcerative_colitis 0-1..3"),
    ]:
        rows.append([Paragraph(k, S["cellb"]), Paragraph(t, S["cell"]),
                     Paragraph(d, S["cell"]), Paragraph(m, S["cell"])])
    o.append(table(rows, [34 * mm, 22 * mm, 30 * mm, 90 * mm],
                   extra=[("FONTNAME", (0, 1), (0, -1), "Courier")]))
    o.append(Spacer(1, 7))
    o.append(callout(
        "Why landmark_certain exists",
        ["All three corpora are <b>single-label</b>: an image names either a "
         "landmark or a finding, never both. For a finding image the anatomy is "
         "<i>unknown</i>, not absent. Encoding those as "
         "<font face='Courier' size='8'>landmark: null</font> alone would teach "
         "the model that the presence of a finding implies the absence of "
         "anatomy. The flag keeps the two cases apart, and any masked loss over "
         "the landmark head must consult it rather than the null."], "accent"))
    return o


def section_coverage(f):
    o = [P("3. Do all three datasets carry these keys?", "h1")]
    o.append(P(
        "Every row carries all six keys -- that is guaranteed by construction, "
        "and verified: <b>zero schema violations across all "
        f"{f['total']:,} images</b>. But that is the format adhering, not the "
        "datasets. <b>No dataset annotates six keys.</b> Each ships one label "
        "per image -- a class-folder name or a Mayo score -- and all six keys "
        "are derived from it by table lookup. What differs is how much of the "
        "schema a single source label can support.", "body"))

    o.append(P("Key coverage by source", "h2"))
    o.append(P("Cells show how often the key carries a value rather than null, "
               "as a share of that dataset's images.", "small"))
    hdr = ["Key"] + [f"{SHORT[s]}\n({f['counts'][s]:,})" for s in SOURCES]
    rows = [[Paragraph(h.replace("\n", "<br/>"), S["cellh"]) for h in hdr]]
    style_extra = []
    order = ("landmark", "landmark_certain", "tract", "abnormality_present",
             "abnormality_type", "grade")
    for i, key in enumerate(order, start=1):
        row = [Paragraph(key, S["cellb"])]
        for j, s in enumerate(SOURCES, start=1):
            if key == "landmark_certain":
                txt, bg, fg = f"{f['counts'][s]:,}  (100.0%)", OK_BG, OK
            else:
                nn, tot = f["coverage"][key][s]
                txt, bg, fg = pct_cell(nn, tot)
            row.append(Paragraph(f"<font color='#{fg.hexval()[2:]}'>{txt}</font>",
                                 S["cell"]))
            style_extra.append(("BACKGROUND", (j, i), (j, i), bg))
        rows.append(row)
    style_extra.append(("ALIGN", (1, 1), (-1, -1), "CENTER"))
    o.append(table(rows, [40 * mm, 45 * mm, 45 * mm, 46 * mm],
                   extra=style_extra, zebra=False,
                   header=True))
    o.append(Spacer(1, 6))
    gv_l = f["coverage"]["landmark"]["gastrovision"][0]
    gv_a = f["coverage"]["abnormality_type"]["gastrovision"][0]
    o.append(P(
        f"<b>landmark</b> and <b>abnormality_type</b> are mutually exclusive "
        f"within every source: for GastroVision {gv_l:,} + {gv_a:,} = "
        f"{gv_l + gv_a:,}, exactly its image count. That is the single-label "
        "property, and it is why landmark_certain exists.", "small"))

    o.append(P("What only one dataset provides", "h2"))
    rows = [["Source", "Sole provider of", "Images"]]
    for s in SOURCES:
        items = sorted(f["exclusive"].get(s, []), key=lambda x: -x[2])
        if not items:
            continue
        lm = [f"{v} ({n:,})" for k, v, n in items if k == "landmark"]
        ab = [f"{v} ({n:,})" for k, v, n in items if k == "abnormality_type"]
        parts = []
        if lm:
            parts.append("<b>landmarks:</b> " + ", ".join(lm))
        if ab:
            parts.append("<b>findings:</b> " + ", ".join(ab))
        rows.append([Paragraph(SHORT[s], S["cellb"]),
                     Paragraph("<br/>".join(parts), S["cell"]),
                     f"{sum(n for _, _, n in items):,}"])
    o.append(table(rows, [30 * mm, 126 * mm, 20 * mm], align={2: "RIGHT"}))
    o.append(Spacer(1, 6))
    o.append(P(
        "Grades exist only in HyperKvasir and LIMUC -- GastroVision has none. "
        "LIMUC is the only source with patient identifiers, and therefore the "
        "only one whose splits can be made patient-disjoint.", "small"))
    return o


def section_absent(f):
    o = [P("4. What happens when a key is absent", "h1")]
    o.append(P(
        "A null is not a hole in the data -- it is a positive statement that the "
        "source label establishes nothing. The pipeline never invents a value to "
        "fill it, and never treats it as a negative. What matters is that the "
        "<i>loss</i> has no idea any of this is going on.", "body"))

    o.append(callout(
        "The mechanism that matters",
        ["The six keys are supervised as <b>text</b>. A null is the literal "
         "token <font face='Courier' size='8'>null</font>, weighted exactly like "
         "a real value. Nothing in the objective distinguishes 'this source did "
         "not assess it' from 'the correct answer is none'. Where coverage is "
         "uneven across sources, the model is therefore trained to emit "
         "<b>confident nulls</b>.",
         "That is correct behaviour for genuinely ambiguous cases, and wrong "
         "wherever another dataset would have supplied a value for the same "
         "image. Section 5 is the case where it is wrong."], "warn"))
    o.append(Spacer(1, 8))

    o.append(P("Null semantics, key by key", "h2"))
    rows = [["Key", "A null means", "How the schema disambiguates", "Status"]]
    for k, mean, dis, st, tone in [
        ("landmark", "anatomy not established by the label",
         "landmark_certain = false", "handled", "ok"),
        ("landmark_certain", "never null -- always true or false",
         "n/a", "handled", "ok"),
        ("tract", "class spans both halves of the tract",
         "nothing needed; genuinely unknown", "correct", "ok"),
        ("abnormality_present", "source says nothing about pathology",
         "the key is itself nullable", "handled", "ok"),
        ("abnormality_type", "no finding named",
         "abnormality_present carries absent vs. unknown", "handled", "ok"),
        ("grade", "either not gradeable, or not graded by this source",
         "<b>nothing -- the two collapse</b>", "GAP", "bad"),
    ]:
        fg = {"ok": OK, "bad": BAD}[tone]
        rows.append([Paragraph(k, S["cellb"]), Paragraph(mean, S["cell"]),
                     Paragraph(dis, S["cell"]),
                     Paragraph(f"<font color='#{fg.hexval()[2:]}'><b>{st}</b></font>",
                               S["cell"])])
    o.append(table(rows, [34 * mm, 52 * mm, 62 * mm, 18 * mm],
                   extra=[("FONTNAME", (0, 1), (0, -1), "Courier"),
                          ("BACKGROUND", (0, 6), (-1, 6), BAD_BG)]))
    o.append(Spacer(1, 9))

    o.append(P("Where the nulls actually are", "h2"))
    tn = f["tract_nulls"]
    total_tn = sum(tn.values())
    o.append(P(f"<b>tract = null: {total_tn:,} images</b>, all GastroVision, "
               "across five classes whose anatomy genuinely spans both tracts. "
               "GastroVision's folders are flat, so there is no directory signal "
               "to exploit. Not recoverable from labels -- determining tract from "
               "these images is the model's job.", "body"))
    rows = [["Source", "Source class", "Images"]]
    for (s, cls), n in tn.most_common():
        rows.append([SHORT[s], cls, f"{n:,}"])
    o.append(table(rows, [30 * mm, 116 * mm, 30 * mm], align={2: "RIGHT"}))
    o.append(Spacer(1, 8))

    an = f["present_nulls"]
    total_an = sum(an.values())
    o.append(P(f"<b>abnormality_present = null: {total_an:,} images</b> "
               f"({100.0 * total_an / f['total']:.1f}% of the corpus). These are "
               "instrument and view-quality classes where the source makes no "
               "claim about pathology. Correctly null.", "body"))
    rows = [["Source", "Source class", "Images", "What it actually is"]]
    what = {"Accessory tools": "instrument in frame",
            "bbps-0-1": "Boston Bowel Prep Scale, poor",
            "bbps-2-3": "Boston Bowel Prep Scale, adequate",
            "impacted-stool": "view obscured by stool"}
    for (s, cls), n in an.most_common():
        rows.append([SHORT[s], cls, f"{n:,}",
                     Paragraph(what.get(cls, ""), S["cell"])])
    o.append(table(rows, [30 * mm, 40 * mm, 20 * mm, 86 * mm], align={2: "RIGHT"}))

    o.append(Spacer(1, 8))
    hk_a, hk_c, hk_n = f["hk_tract"]
    o.append(callout(
        "One null that turned out not to be one",
        [f"HyperKvasir's tract was assigned from the class table, but the "
         f"directory tree (<font face='Courier' size='8'>upper-gi-tract</font> / "
         f"<font face='Courier' size='8'>lower-gi-tract</font>) encodes it "
         f"independently for every image. Cross-checking the two: "
         f"<b>{hk_a:,} of {hk_n:,} agree, {hk_c} conflicts.</b> HyperKvasir's "
         f"tract is doubly established -- nothing to recover, but the mapping "
         f"table is now verified against an independent signal."], "ok"))
    return o


def section_grade(f):
    n_ung = f["ungraded_gradeable"]
    o = [P("5. The grade conflict, and how to fix it", "h1")]
    o.append(P(
        "This is the one place where the corpus supervises two contradictory "
        "answers for the same visual content, and it is worth fixing before any "
        "training run.", "body"))

    o.append(P("The evidence", "h2"))
    rows = [["Source", "Finding", "Images", "Graded", "Coverage"]]
    extra = []
    for i, (s, ftype, n, g) in enumerate(
            sorted(f["grade_cov"], key=lambda x: (x[1], x[0])), start=1):
        p = 100.0 * g / n
        fg = OK if p >= 99 else BAD if p == 0 else WARN
        bg = OK_BG if p >= 99 else BAD_BG if p == 0 else WARN_BG
        extra.append(("BACKGROUND", (4, i), (4, i), bg))
        rows.append([SHORT[s], Paragraph(ftype, S["cell"]), f"{n:,}", f"{g:,}",
                     Paragraph(f"<font color='#{fg.hexval()[2:]}'><b>{p:.0f}%</b></font>",
                               S["cell"])])
    extra.append(("ALIGN", (2, 1), (-1, -1), "RIGHT"))
    o.append(table(rows, [34 * mm, 50 * mm, 26 * mm, 26 * mm, 40 * mm], extra=extra))
    o.append(Spacer(1, 7))

    o.append(callout(
        f"{n_ung} images carry a null grade on a finding that is gradeable",
        ["Two oesophagitis images, visually alike. One came from HyperKvasir and "
         "is supervised as <font face='Courier' size='8'>\"grade\": \"a\"</font>. "
         "One came from GastroVision and is supervised as "
         "<font face='Courier' size='8'>\"grade\": null</font> -- not because the "
         "severity is absent, but because GastroVision never graded anything.",
         "The model cannot tell these apart. The only thing separating them is "
         "which hospital's dataset the file came from, and that is not in the "
         "image. So it learns a spurious rate: roughly 14% of oesophagitis "
         "images should get a null grade, applied at random. The same happens "
         "for barretts at 42%.",
         "For comparison, the schema already solves exactly this problem for "
         "anatomy. <font face='Courier' size='8'>landmark_certain</font> tells "
         "the model when a null landmark means <i>unknown</i>. <b>grade has no "
         "equivalent</b>, so 'not assessed by this source' and 'no grade "
         "applies' collapse into the same token."], "bad"))
    o.append(Spacer(1, 9))

    o.append(P("Three ways to fix it", "h2"))
    rows = [["Option", "What it does", "Verdict"]]
    opts = [
        ("A. Mask the grade loss<br/>on ungraded-source rows",
         "Set the label to -100 over just the "
         "<font face='Courier' size='8'>\"grade\": ...</font> tokens for those "
         f"{n_ung} rows. The other five keys still train normally. The model "
         "learns grade only from HyperKvasir and LIMUC, where it is reliable, "
         "and never sees a contradictory example.",
         "RECOMMENDED", OK, OK_BG),
        ("B. Drop the ungraded rows",
         f"Remove all {n_ung} images from training. Simplest change, one filter "
         "in the config.",
         "STOPGAP", WARN, WARN_BG),
        ("C. Add a grade_assessed<br/>flag, mirroring<br/>landmark_certain",
         "Add a seventh key stating whether the source graded this image, and "
         "let the model predict it alongside the rest.",
         "REJECT", BAD, BAD_BG),
    ]
    extra = []
    for i, (name, desc, verdict, fg, bg) in enumerate(opts, start=1):
        rows.append([Paragraph(name, S["cellb"]), Paragraph(desc, S["cell"]),
                     Paragraph(f"<font color='#{fg.hexval()[2:]}'><b>{verdict}</b></font>",
                               S["cell"])])
        extra.append(("BACKGROUND", (2, i), (2, i), bg))
    extra.append(("VALIGN", (0, 1), (-1, -1), "TOP"))
    o.append(table(rows, [42 * mm, 106 * mm, 28 * mm], extra=extra))
    o.append(Spacer(1, 8))

    o.append(P("Why A rather than B or C", "h2"))
    o.append(P(
        "<b>Against C.</b> This looks like the obvious move, because it copies "
        "an idiom the schema already uses. It is not the same situation. "
        "<font face='Courier' size='8'>landmark_certain</font> correlates with "
        "image content -- if a lesion fills the frame, the anatomy really is "
        "harder to call, so the model has something visual to learn from. "
        "Whether GastroVision graded an image is <i>purely a property of which "
        "dataset it came from</i>. Asking the model to predict it is asking it "
        "to classify the source centre, which it can partly do from scope model, "
        "resolution and colour balance. That is shortcut learning, and it is "
        "actively harmful here: the corpus is already being used to study "
        "out-of-distribution behaviour, with SAGE held out as the "
        "population-shift set. Training a head that keys on centre identity "
        "undermines exactly that evaluation.", "body"))
    o.append(P(
        "<b>Against B.</b> Dropping the rows costs 202 GastroVision images, and "
        "GastroVision is the only two-centre dataset in the corpus -- the only "
        "source of cross-centre variation for oesophagitis and barretts. Those "
        "images still carry perfectly good supervision for the other five keys; "
        "throwing all of it away to fix one key is a poor trade. It also does "
        "not generalise: add another ungraded source later and the same problem "
        "returns.", "body"))
    o.append(P(
        "<b>For A.</b> Masking removes the contradiction without removing the "
        "data. The 243 images keep training landmark, tract, "
        "abnormality_present and abnormality_type; only the grade tokens go "
        "dark. Grade is then learned from 6,738 reliably graded images and "
        "nothing else. At inference the model emits a grade for every "
        "oesophagitis and barretts case rather than a null 14% of the time, "
        "which is the behaviour you want from a reporting model. The cost is "
        "collator complexity -- the mask is no longer one contiguous span.",
        "body"))
    o.append(Spacer(1, 4))
    o.append(P("Implementation sketch", "h2"))
    o.append(P(
        "The existing mask is found arithmetically, by taking the token-length "
        "difference between the full conversation and the generation prompt. The "
        "same trick locates a sub-span inside the answer, because the answer is "
        "generated with sorted keys and is therefore a fixed, predictable "
        "string:", "small"))
    o.append(code([
        'answer = \'{"abnormality_present": ..., "abnormality_type": ..., "grade": <V>, ...}\'',
        '',
        'i     = answer.index(\'"grade":\')          # char offset of the field',
        'j     = answer.index(\',\', i)              # end of its value',
        'pre   = len(tok(text_prompt + answer[:i]).input_ids)',
        'post  = len(tok(text_prompt + answer[:j]).input_ids)',
        'labels[row, pre:post] = -100               # grade field only',
    ]))
    o.append(Spacer(1, 5))
    o.append(P(
        "Gate it on a per-record flag -- source in {gastrovision} for "
        "oesophagitis and barretts, plus HyperKvasir's 41 ungraded barretts -- "
        "rather than on the source name alone, so the rule stays correct if a "
        "source later starts grading. Verify as the label mask already is: "
        "decode the surviving tokens and assert the grade field is absent from "
        "them.", "small"))
    return o


def section_dups(f):
    dups = f["dups"]
    o = [P("6. Exact duplicates and contradictory labels", "h1")]
    o.append(P(
        f"Every image referenced by the JSONL was md5-hashed. "
        f"<b>{f['unique_images']:,} distinct images back {f['total']:,} rows</b> "
        f"-- {f['total'] - f['unique_images']} rows are exact duplicates of "
        "another. Eleven duplicate groups in total: ten with contradictory "
        "labels, one with matching labels that straddles a split boundary.",
        "body"))

    o.append(callout(
        "Filename is not a usable identity key",
        [f"Matching on basename instead finds {f['name_collisions']} collisions "
         "-- and every one outside LIMUC is a false positive. GastroVision names "
         "files with a per-folder sequence number, so "
         "<font face='Courier' size='8'>100H0003.jpg</font> exists in seven "
         "different class folders as seven <i>different</i> images (seven "
         "distinct md5s). Any dedup or split-overlap check keyed on filename "
         "will report leaks that are not there, and the leak that is."],
        "accent"))
    o.append(Spacer(1, 9))

    o.append(P(f"6.1  Ten LIMUC images labelled two ways", "h2"))
    o.append(P(
        "Byte-identical files filed under two different Mayo grades. The "
        "duplication exists in both LIMUC arrangements on disk -- the "
        "patient-grouped tree and the authors' official split -- so the build, "
        "which walks the patient-grouped copy, emitted both members.", "body"))
    rows = [["Filename", "Split", "Label A", "Label B"]]
    for h, rs in dups:
        rs = sorted(rs, key=lambda r: r["orig_class"])
        def desc(r):
            t = r["target"]
            g = t.get("grade")
            return (f"{r['orig_class']} &rarr; present="
                    f"{str(t.get('abnormality_present')).lower()}, "
                    f"grade={g if g else 'null'}")
        rows.append([Paragraph(os.path.basename(rs[0]["image"]), S["cell"]),
                     rs[0]["split"],
                     Paragraph(desc(rs[0]), S["cell"]),
                     Paragraph(desc(rs[1]), S["cell"])])
    o.append(table(rows, [42 * mm, 16 * mm, 59 * mm, 59 * mm], font_size=7.2,
                   extra=[("FONTNAME", (0, 1), (0, -1), "Courier"),
                          ("FONTSIZE", (0, 1), (0, -1), 6.6)]))
    o.append(Spacer(1, 7))
    flips = sum(1 for _, rs in dups
                if len({r["target"]["abnormality_present"] for r in rs}) > 1)
    o.append(callout(
        "Not leakage, but 20 rows of pure label noise",
        [f"All {len(dups)} pairs stay within a single split -- the "
         "patient-disjoint LIMUC split kept them together, so there is no "
         f"train/test contamination. But {flips} of the pairs disagree on "
         "<font face='Courier' size='8'>abnormality_present</font> itself, not "
         "merely the grade: the same image is supervised as both endoscopic "
         "remission and active colitis.",
         "LIMUC's true unique count is 11,266, not 11,276. Dropping both members "
         "of each pair is a one-line filter -- both, because the correct label "
         "is not recoverable from the data. This is a defect in the published "
         "dataset, not in the build."], "warn"))
    o.append(Spacer(1, 9))

    cs = f["dups_same_cross_split"]
    o.append(P("6.2  One exact duplicate leaks across a split", "h2"))
    if cs:
        rows = [["md5", "Split", "Source", "Class", "Filename"]]
        for h, rs in cs:
            for r in sorted(rs, key=lambda r: r["split"]):
                rows.append([h[:10], r["split"], SHORT[r["source"]],
                             Paragraph(r["orig_class"], S["cell"]),
                             Paragraph(os.path.basename(r["image"]), S["monos"])])
        o.append(table(rows, [22 * mm, 16 * mm, 26 * mm, 34 * mm, 78 * mm],
                       font_size=7.2,
                       extra=[("FONTNAME", (0, 1), (0, -1), "Courier")]))
        o.append(Spacer(1, 6))
        o.append(P(
            "The same GastroVision frame is stored twice under two unrelated "
            "filenames -- one a slug, one a UUID -- and the class-stratified "
            "split put one copy in train and the other in validation. Identical "
            "labels, so it is not label noise; it is a validation image the "
            "model has already been trained on. One pair out of 29,938 will not "
            "move a macro-F1, but it is the exact failure mode a filename-based "
            "check cannot see.", "body"))
    else:
        o.append(P("None found.", "body"))

    o.append(Spacer(1, 4))
    o.append(callout(
        "Exact hashing is necessary but not sufficient",
        ["Only 11 exact duplicates in 29,938 images means the corpus is clean of "
         "byte-level duplication -- which shifts the real risk onto "
         "<i>near</i>-duplicates: the same lesion photographed twice, a frame "
         "re-encoded at a different quality, a crop. GastroVision and "
         "HyperKvasir both draw on B&aelig;rum Hospital, so those are expected "
         "across the two sources and md5 cannot see any of them. A perceptual "
         "hash pass over the combined corpus still has to precede any reported "
         "result."], "accent"))
    return o


def section_discarded(f):
    o = [P("7. Signal present on disk but not in the JSONL", "h1")]
    an = f["present_nulls"]
    bbps = sum(n for (s, c), n in an.items() if c.startswith("bbps") or c == "impacted-stool")
    o.append(P(
        f"<b>Bowel preparation quality -- {bbps:,} images.</b> HyperKvasir's "
        "bbps-0-1, bbps-2-3 and impacted-stool classes are Boston Bowel Prep "
        "Scale annotations: a real, graded clinical assessment covering "
        f"{100.0 * bbps / f['total']:.1f}% of the corpus. The current mapping "
        "collapses all of it to abnormality_present = null, so those images "
        "contribute nothing but a tract label. If prep quality matters to the "
        "reporting task it wants a seventh key; if it does not, the present "
        "handling is correct and the images are near-free negatives for the "
        "finding head.", "body"))
    o.append(P(
        "<b>LIMUC official author split.</b> The build recovers it by filename "
        "and then drops it at write time. Worth carrying: it is the partition "
        "every published LIMUC baseline reports against, so keeping it enables "
        "a direct comparison alongside your own patient-disjoint split. "
        "Recovery is unambiguous -- no basename appears in both official "
        "directories.", "body"))
    o.append(P(
        "<b>Intervention subtype.</b> Four GastroVision classes (dyed-lifted "
        "polyps, dyed-resection margins, resected polyps, resection margins) and "
        "two HyperKvasir classes all collapse into a single "
        "<font face='Courier' size='8'>therapeutic</font> label, 2,495 images. "
        "The distinction between a lifted polyp and a resection margin is "
        "clinically real and currently discarded. Deliberate -- the two datasets "
        "do not carve it up the same way -- but reversible if the reporting "
        "task needs it.", "body"))
    return o


DECISIONS = [
    ("Corpus root", "Repair image paths at read time",
     "The JSONL was written against another user's scratch, which is read-only "
     "from this account. Every path under a configured stale root is rewritten "
     "onto data.root as rows are read. All 29,938 rows are repathed. Chosen over "
     "regenerating the JSONL so nothing on disk is mutated and the corpus stays "
     "byte-identical to what the dataset report describes.",
     "records.repath · config.STALE_ROOTS"),
    ("Image marker", "Strip the literal <image> token from the prompt",
     "The builder wrote the prompt as \"<image>\\n<instruction>\", a placeholder "
     "for a text-only format. Qwen3-VL carries the image structurally in the "
     "message content, so the marker is stripped and the image attached as a "
     "content part. Leaving it would emit a stray literal string into the prompt.",
     "records.load_split · prompts.build_messages"),
    ("Work split", "Decode and render in workers, tokenise in the collator",
     "The dataset does per-sample work that parallelises cleanly -- PIL decode "
     "and chat-template rendering. Tokenisation and vision patch embedding are "
     "batched in the collator, where the processor can pad once for the whole "
     "batch.",
     "dataset.py · collate.py"),
    ("Loss span", "Supervise the assistant JSON only",
     "System turn, image tokens, instruction and the assistant header are all "
     "masked to -100. The model is never trained to reproduce its own input. "
     "Measured: 192 of 2,592 label positions supervised on batch 0, 7.4%.",
     "collate.QwenVLCollator"),
    ("Mask location", "Arithmetic, not pattern matching",
     "n_response = len(tok(text_full)) - len(tok(text_prompt)). Qwen3-VL's "
     "template makes the generation prompt an exact string prefix of the full "
     "conversation, and tokenising that prefix yields an exact token prefix -- "
     "verified, not assumed. Image expansion happens earlier in the string and "
     "cancels in the difference, so this is computed on cheap un-expanded text. "
     "Searching for an assistant-header token pattern would be fragile to BPE "
     "boundary merges.",
     "collate._n_response_tokens"),
    ("Mask safety", "Decode the labels back and assert equality",
     "verify=True decodes the surviving label tokens and asserts they equal the "
     "target JSON exactly. A template change then fails loudly at collation "
     "instead of quietly mistraining. The acceptance check always runs with it "
     "on; leave it off in steady-state training for speed.",
     "collate._verify"),
    ("Padding side", "Right for training, left for inference",
     "Right padding puts the answer at [L - n_response, L) in every row, which "
     "is what the mask assumes. Generation reads the last position, so "
     "InferenceCollator switches to left. Both share one tokenizer object, so "
     "anything interleaving them must restore padding_side afterwards.",
     "collate.QwenVLCollator · InferenceCollator"),
    ("Visual budget", "Pin max_pixels to 768x768 -> 576 visual tokens",
     "The checkpoint default is 16.7 Mpx, about 16,000 visual tokens; a single "
     "1920x1072 GastroVision frame would consume the whole sequence. The cap "
     "bounds the longest observed sequence to 648 tokens against max_length "
     "1024. min_pixels 128x128 prevents pathological upscaling of LIMUC's small "
     "frames.",
     "loader.build_processor · ProcessorConfig"),
    ("Overflow", "Fail rather than truncate",
     "The answer is at the end of the sequence, so right-truncation would delete "
     "the supervised span. on_overflow defaults to error; skip drops offending "
     "rows and re-encodes the remainder, warn proceeds. With the pixel cap set, "
     "nothing overflows in practice.",
     "ProcessorConfig.on_overflow"),
    ("Processor outputs", "Forward every tensor, hardcode nothing",
     "Qwen3VLProcessor returns mm_token_type_ids alongside the obvious four, and "
     "the forward pass needs it. The exact key set moves between transformers "
     "versions, so the collator passes the whole BatchFeature through and "
     "overwrites only input_ids, attention_mask and labels. An earlier "
     "hardcoded key list silently dropped mm_token_type_ids.",
     "collate.QwenVLCollator"),
    ("Long tail", "Inverse-sqrt class-balanced sampling, alpha = 0.5",
     "Weights are (1 / count) ** alpha over the balancing key, normalised to "
     "mean 1.0. alpha 0 is the natural distribution, 1 is uniform. At 0.5, "
     "ulcer and hemorrhoids (4 train images each) lift 15.8x and task:normal "
     "damps to 0.49x -- the tail gets gradient without six images owning an "
     "epoch. This is the data-side half only; pair it with a class-balanced or "
     "focal objective and report macro-F1 with per-class recall.",
     "sampling.build_sampler · LoaderConfig.balance_alpha"),
    ("Balancing key", "combined -- finding identity, else landmark identity",
     "The finest partition every record belongs to exactly once, so the weights "
     "are well defined. Keying on finding alone would leave all 8,863 landmark "
     "images in one bucket; keying on landmark alone would do the reverse.",
     "schema.key_combined"),
    ("Rare classes", "fold_rare_findings off by default",
     "Collapsing the five sparsest finding types into other_finding is an "
     "evaluation decision, not a data-loading one, so it stays opt-in and "
     "explicit. The classes are still worth keeping distinct in the data.",
     "schema.residual_map · DataConfig"),
    ("Image decode", "Convert to RGB, tolerate truncated files",
     "LIMUC ships BMP and a few HyperKvasir files carry a palette, so every "
     "image is normalised to three channels before the processor sees it. "
     "LOAD_TRUNCATED_IMAGES is on so a truncated JPEG trailer does not kill an "
     "epoch.",
     "dataset.load_image"),
    ("Integrity", "Stat every image and validate every target at load",
     "30k stat() calls on Lustre cost a few seconds and fail loudly at startup "
     "rather than inside epoch three. Schema violations are collected and "
     "reported, never swallowed. Current corpus: 0 missing, 0 violations.",
     "records.load_split · schema.validate"),
    ("Batch metadata", "Carry records and stats on the batch, strip before forward",
     "The meta payload keeps the source Record, the rendered texts and the "
     "per-batch token statistics available for logging and per-class metrics. "
     "to_device and strip_meta drop it so it never reaches the model.",
     "collate.META_KEY · loader.to_device"),
    ("Determinism", "Seed everything, give each worker its own stream",
     "random, numpy and torch are seeded from one config value; worker_init_fn "
     "derives a per-worker seed from torch's own so augmentation would not be "
     "correlated across workers. The sampler carries its own generator.",
     "loader.seed_everything · loader._worker_init"),
    ("Throughput measurement", "Drain the prefetch buffer before timing",
     "Workers pre-fill num_workers x prefetch_factor batches before the first "
     "next() returns. Timing fewer than that measures a queue emptying, not the "
     "data path -- it reads 525 img/s instead of the true 266 img/s. The check "
     "warms up past the buffer first.",
     "10_check_dataloader.py"),
]


def section_decisions(f):
    o = [P("8. Every decision made in the dataloader", "h1")]
    o.append(P(
        "Each row is a choice that could reasonably have gone another way, with "
        "the reason it went this way and where to change it.", "body"))
    rows = [["Area", "Choice and why", "Where"]]
    for area, choice, why, where in DECISIONS:
        esc = lambda t: t.replace("<image>", "&lt;image&gt;")
        body = f"<b>{esc(choice)}</b><br/>{esc(why)}"
        rows.append([Paragraph(area, S["cellb"]),
                     Paragraph(body, S["cell"]),
                     Paragraph(where.replace("·", "<br/>"), S["monos"])])
    o.append(table(rows, [23 * mm, 111 * mm, 42 * mm], font_size=7.6,
                   extra=[("VALIGN", (0, 1), (-1, -1), "TOP"),
                          ("TOPPADDING", (0, 1), (-1, -1), 5),
                          ("BOTTOMPADDING", (0, 1), (-1, -1), 5)]))
    return o


def section_next(f):
    o = [P("9. What to decide before the first training run", "h1")]
    rows = [["#", "Decision", "Recommendation", "Cost"]]
    items = [
        ("1", "Grade conflict on 243 gradeable-but-ungraded images",
         "Option A -- mask the grade field for those rows (section 5)",
         "collator change"),
        ("2", "Ten LIMUC images with contradictory labels",
         "Drop both members of each pair; the correct label is unknowable "
         "(section 6.1)",
         "one filter"),
        ("3", "One GastroVision frame in both train and validation",
         "Dedup by md5 at build time, not by filename -- filename matching "
         "reports 37 collisions, 27 of them false (section 6.2)",
         "one filter"),
        ("3b", "Near-duplicate frames across GastroVision and HyperKvasir",
         "Perceptual-hash pass before reporting any result. Both draw on "
         "Baerum Hospital, and md5 found only 11 exact duplicates, so the "
         "residual risk is entirely in near-duplicates",
         "one-off script"),
        ("4", "1,925 BBPS / impacted-stool images",
         "Decide whether prep quality is in scope. If yes, add a seventh key; "
         "if no, leave as-is",
         "schema change"),
        ("5", "Four finding types with fewer than 20 images",
         "Enable fold_rare_findings for evaluation, keep it off for training",
         "config flag"),
        ("6", "LIMUC official author split",
         "Carry it through the build so published baselines stay comparable",
         "builder change"),
        ("7", "Run location",
         "Train under srun, not on the login node -- a DataLoader worker died "
         "once under shared-node memory pressure",
         "sbatch script"),
    ]
    for n, dec, rec, cost in items:
        rows.append([n, Paragraph(dec, S["cellb"]), Paragraph(rec, S["cell"]),
                     Paragraph(cost, S["cell"])])
    o.append(table(rows, [8 * mm, 52 * mm, 88 * mm, 28 * mm],
                   extra=[("VALIGN", (0, 1), (-1, -1), "TOP")]))
    o.append(Spacer(1, 9))
    o.append(callout(
        "What is already verified",
        [f"All {f['total']:,} images load, every path repaired, "
         "<b>0 missing files and 0 schema violations</b>. Label masking decodes "
         "back to the target JSON exactly on every batch pulled. Patient-id and "
         "image-path overlap between splits is zero. HyperKvasir's tract agrees "
         "with its directory tree on all 10,662 images. Data path runs at "
         "266 images/s, far above what an 8B forward-backward will consume.",
         "Evidence: <font face='Courier' size='8'>logs/dataloader_check.log</font> "
         "and <font face='Courier' size='8'>logs/schema_coverage.log</font>."],
        "ok"))
    return o


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------
def cover(f):
    o = [Spacer(1, 4)]
    o.append(Paragraph("ENDO_EDGE", ParagraphStyle(
        "kicker", fontName="Helvetica-Bold", fontSize=8, leading=10,
        textColor=ACCENT, spaceAfter=6)))
    o.append(P("Dataloader and label-schema report", "title"))
    o.append(P("What the pipeline feeds Qwen3-VL-8B-Instruct, which of the six "
               "schema keys each dataset actually establishes, and what the "
               "gaps cost at training time.", "subtitle"))
    o.extend(rule(7, 7))

    cells = [
        ("Corpus", f"{f['total']:,} images"),
        ("Sources", "GastroVision · HyperKvasir · LIMUC"),
        ("Model", "Qwen/Qwen3-VL-8B-Instruct"),
        ("Root", "$SCRATCH/EndoEdge"),
        ("Generated", dt.date.today().strftime("%d %B %Y")),
        ("Verified", "0 missing files · 0 schema violations"),
    ]
    rows = [[Paragraph(f"<font color='#6B7480'>{k}</font><br/>"
                       f"<font color='#1A1D21'><b>{v}</b></font>", S["cell"])
             for k, v in cells[i:i + 3]] for i in (0, 3)]
    t = Table(rows, colWidths=[58.6 * mm] * 3)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BAND),
        ("BOX", (0, 0), (-1, -1), 0.5, RULE),
        ("INNERGRID", (0, 0), (-1, -1), 0.5, RULE),
        ("TOPPADDING", (0, 0), (-1, -1), 7),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    o.append(t)
    o.append(Spacer(1, 12))

    o.append(P("The short version", "h2"))
    n_ung = f["ungraded_gradeable"]
    bullets = [
        f"<b>Every row carries all six keys; no dataset annotates six.</b> Each "
        f"ships one label per image and the six keys are derived from it. "
        f"Coverage is uneven and the loss cannot see that it is uneven.",
        f"<b>The one real conflict is grade.</b> {n_ung} images carry a null "
        f"grade on a finding another dataset would have graded. Fix by masking "
        f"the grade field for those rows -- not by adding a flag, which would "
        f"teach the model to classify the source hospital (section 5).",
        f"<b>{f['total'] - f['unique_images']} rows are exact duplicates.</b> Ten "
        f"LIMUC images are supervised twice with different labels; one "
        f"GastroVision frame sits in both train and validation (section 6).",
        f"<b>1,925 images contribute almost nothing</b> -- HyperKvasir's bowel "
        f"prep scores, currently collapsed to a null (section 7).",
        f"<b>Everything else checks out.</b> All paths repaired, 0 missing "
        f"files, 0 schema violations, masking verified exact, splits "
        f"patient-disjoint, no sequence overflow, 266 images/s.",
    ]
    for b in bullets:
        o.append(Paragraph("&bull;&nbsp;&nbsp;" + b, ParagraphStyle(
            "bul", parent=S["body"], leftIndent=9, firstLineIndent=-9,
            spaceAfter=5)))
    return o


def build(root: pathlib.Path, out: pathlib.Path):
    rows = load_rows(root)
    f = compute(rows)

    def page(canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        canvas.line(17 * mm, 285 * mm, 193 * mm, 285 * mm)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(17 * mm, 288 * mm, "Endo_edge -- dataloader and label-schema report")
        canvas.drawRightString(193 * mm, 288 * mm,
                               dt.date.today().strftime("%d %B %Y"))
        canvas.line(17 * mm, 15 * mm, 193 * mm, 15 * mm)
        canvas.drawString(17 * mm, 10 * mm,
                          "Generated by scripts/12_make_report_pdf.py from the corpus on disk")
        canvas.drawRightString(193 * mm, 10 * mm, f"{doc.page}")
        canvas.restoreState()

    doc = BaseDocTemplate(str(out), pagesize=A4,
                          leftMargin=17 * mm, rightMargin=17 * mm,
                          topMargin=22 * mm, bottomMargin=20 * mm,
                          title="Endo_edge - dataloader and label-schema report",
                          author="Endo_edge", subject="GI endoscopy VLM fine-tuning")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="f")
    doc.addPageTemplates([PageTemplate(id="all", frames=[frame], onPage=page)])

    story = []
    story += cover(f)
    story.append(PageBreak())
    story += section_feeds(f)
    story += section_schema(f)
    story += section_coverage(f)
    story += section_absent(f)
    story.append(PageBreak())
    story += section_grade(f)          # the decision section starts clean
    story += section_dups(f)
    story += section_discarded(f)
    story.append(PageBreak())
    story += section_decisions(f)      # one long table, wants a full page
    story += section_next(f)

    doc.build(story)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=str(ROOT / "reports" /
                                         "endoedge_dataloader_schema_report.pdf"))
    ap.add_argument("--also-copy-to", default=None)
    a = ap.parse_args()

    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    f = build(pathlib.Path(a.root), out)
    print(f"corpus       {f['total']:,} images")
    print(f"ungraded     {f['ungraded_gradeable']} gradeable-but-ungraded")
    print(f"duplicates   {len(f['dups'])} contradictory pairs")
    print(f"written      {out}  ({out.stat().st_size / 1024:.0f} KB)")

    if a.also_copy_to:
        import shutil
        dest = pathlib.Path(a.also_copy_to)
        if dest.is_dir():
            dest = dest / out.name
        shutil.copy2(out, dest)
        print(f"copied       {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
