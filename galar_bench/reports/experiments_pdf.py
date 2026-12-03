"""PDF: pipeline experiments for the Galar frame read (dev videos 31 + 1, test video 21).

    python -m galar_bench.reports.experiments_pdf --notes outputs/benchmarks/experiments_notes.json \
        --out reports/Galar_GPT_experiments_v21_partial.pdf

Reads the experiment tables written by eval.experiments (exp_dev_all.csv, exp_dev_win.csv,
exp_test_v21.csv) and the per-variant metrics under outputs/runs/<run>/eval/exp_<name>/.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib.units import mm
from reportlab.platypus import CondPageBreak, KeepTogether, SimpleDocTemplate, Spacer

from galar_bench import config, taxonomy
from galar_bench.data.galar_labels import load_video
from galar_bench.pipeline.anatomy_colour import FEATURES, change_point, frame_features
from reportlab.lib.styles import ParagraphStyle

from galar_bench.reports.dataset_pdf import CALLOUT, CELL, H1, H2, PAGE_W, SMALL, SUB, TITLE, P, bullets, fig, table
from galar_bench.reports.eval_pdf import pc, report_box
from galar_bench.reports.figures import INK2, SECTION_COLOR, SERIES, _save

B = config.OUTPUT_DIR / "benchmarks"
CELL_S = ParagraphStyle("cell_s", parent=CELL, fontSize=6.2, leading=7.6)


def _footer(canvas, doc):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    canvas.saveState()
    canvas.setFont("DejaVu", 7)
    canvas.setFillColor(colors.HexColor("#52514e"))
    canvas.drawString(15 * mm, 10 * mm, "Galar report benchmark — GPT pipeline experiments")
    canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"page {doc.page}")
    canvas.restoreState()


def _box(rep: dict):
    return report_box([(s["section"].title(), s["lines"]) for s in rep["sections"]], rep["impression"], None)


def _tag(name: str) -> str:
    return "exp_" + re.sub(r"[^A-Za-z0-9_.+-]", "_", name)


def _metrics(run: str, name: str) -> dict:
    return json.loads((config.OUTPUT_DIR / "runs" / run / "eval" / _tag(name) / "metrics.json").read_text())


# ── figures ──────────────────────────────────────────────────────────────────
def fig_variants(df: pd.DataFrame, gt_eps: int, gt_frames: int, name: str) -> Path:
    df = df.iloc[::-1]
    y = np.arange(len(df))
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.26 * len(df) + 1.1), sharey=True)
    panels = [("gpt_episodes", f"finding episodes reported (GT {gt_eps})", gt_eps),
              ("flagged_frames", f"frames flagged abnormal (GT {gt_frames})", gt_frames),
              ("anatomy_acc", "section accuracy (%)", None)]
    for ax, (col, title, ref) in zip(axes, panels, strict=True):
        vals = df[col].to_numpy(dtype=float) * (100 if col == "anatomy_acc" else 1)
        ax.barh(y, vals, 0.62, color=SERIES[0])
        for yi, v in zip(y, vals, strict=True):
            ax.text(v + (vals.max() * 0.02), yi, f"{v:.0f}", va="center", fontsize=6.2, color=INK2)
        if ref is not None:
            ax.axvline(ref, color=SERIES[1], lw=1.4)
        ax.set_title(title, fontsize=7.4)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_xlim(0, vals.max() * 1.18 if vals.max() else 1)
    axes[0].set_yticks(y, df["variant"], fontsize=6.6)
    fig.suptitle("Test video 21 (first 2,982 frames): every variant, same scoring", fontsize=8.5)
    return _save(fig, name)


def fig_tracks(video: int, max_rows: int, tracks: list[tuple[str, str, dict | None]], name: str) -> Path:
    gt = load_video(video)
    gt = gt[gt["row"] < max_rows]
    from galar_bench.eval import postprocess
    nn = len(gt)
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * (len(tracks) + 1) + 0.9))

    def draw(yv, rows, secs):
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or secs[i] != secs[start]:
                stop = rows[i] if i < len(rows) else nn
                ax.barh(yv, stop - rows[start], left=rows[start], color=SECTION_COLOR[secs[start]], height=0.62,
                        linewidth=0)
                start = i
    draw(0, np.arange(nn), gt["section"].to_numpy())
    labels = ["ground truth"]
    for k, (label, run, post) in enumerate(tracks, 1):
        preds = {p["order"]: p for p in json.loads((config.OUTPUT_DIR / "runs" / run / "predictions.json").read_text())}
        preds = postprocess.apply(preds, post)
        ok = [preds[o] for o in sorted(preds) if preds[o]["status"] == "success"]
        draw(k, np.array([p["row"] for p in ok]), [p["section"] for p in ok])
        labels.append(label)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, nn)
    ax.set_xlabel("stored-frame row")
    ax.grid(axis="y", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=SECTION_COLOR[s]) for s in taxonomy.SECTIONS], taxonomy.SECTIONS,
              ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0 + 0.9 / (len(labels) + 1)), fontsize=7)
    ax.set_title(f"Video {video}: section per frame by anatomy method", pad=24)
    return _save(fig, name)


def fig_colour(sources: list[tuple[int, str]], name: str) -> Path:
    fig, axes = plt.subplots(1, len(sources), figsize=(7.4, 2.3), sharey=True)
    for ax, (video, src) in zip(np.atleast_1d(axes), sources, strict=True):
        fr = [f for f in json.loads((config.OUTPUT_DIR / "runs" / src / "frames.json").read_text())
              if not f["is_blurry"] and not f["is_redundant"]]
        rows = np.array([f["row"] for f in fr])
        br = np.array([frame_features(f["jpeg"])[FEATURES.index("B/R")] for f in fr])
        smooth = pd.Series(br).rolling(15, center=True, min_periods=1).median().to_numpy()
        ax.plot(rows, br, ".", ms=1.6, color=SERIES[0], alpha=0.35)
        ax.plot(rows, smooth, color=SERIES[0], lw=1.6)
        cp = change_point([f["jpeg"] for f in fr])
        gt = load_video(video).set_index("row")["section"]
        si = [r for r in rows if gt[r] == "small intestine"]
        if si:
            ax.axvline(si[0], color=INK2, lw=1.2, ls="--", label="annotated entry")
        verdict = "no change point"
        if cp["index"] is not None:
            ax.axvline(rows[cp["index"]], color=SERIES[1], lw=1.4, label="change point")
            verdict = f"{'accepted' if cp['accepted'] else 'rejected'}: B/R {cp['br_before']:.2f} -> {cp['br_after']:.2f}"
        ax.set_title(f"video {video}\n{verdict}", fontsize=6.8)
        ax.set_xlabel("row", fontsize=7)
        ax.set_ylim(0.15, 0.95)
        ax.tick_params(labelsize=6.5)
    np.atleast_1d(axes)[0].set_ylabel("blue / red ratio", fontsize=7)
    np.atleast_1d(axes)[0].legend(loc="lower left", fontsize=5.8, frameon=False)
    fig.suptitle("Colour signal used for the stomach / small-bowel boundary (kept frames; line = rolling median)",
                 fontsize=8, y=1.08)
    return _save(fig, name)


# ── document ───────────────────────────────────────────────────────────────────
COLS = ["variant", "events_found_right_label", "gpt_episodes", "gpt_episodes_matching", "flagged_frames",
        "any_sens", "any_spec", "any_ppv", "P2_gpt_episodes", "anatomy_acc", "cost_usd"]
HEAD = ["Variant", "Found", "Eps", "Real", "Flag", "Sens", "Spec", "PPV", "P2 eps", "Anat.", "Cost"]


def rows_of(df: pd.DataFrame) -> list[list[str]]:
    out = []
    for _, r in df.iterrows():
        out.append([r["variant"], f"{int(r['events_found_right_label'])}/{int(r['gt_events'])}", f"{int(r['gpt_episodes'])}",
                    f"{int(r['gpt_episodes_matching'])}", f"{int(r['flagged_frames'])}/{int(r['gt_abnormal_frames'])}",
                    pc(r["any_sens"]), pc(r["any_spec"]), pc(r["any_ppv"], 1),
                    f"{int(r['P2_gpt_episodes'])}" if "P2_gpt_episodes" in r and pd.notna(r["P2_gpt_episodes"]) else "-",
                    pc(r["anatomy_acc"]), f"${r['cost_usd']:.2f}"])
    return out


def build(notes: dict, out: Path) -> Path:
    test = pd.read_csv(B / "exp_test_v21.csv")
    dev = pd.concat([pd.read_csv(B / "exp_dev_all.csv"), pd.read_csv(B / "exp_dev_win.csv")], ignore_index=True)
    dev = dev.drop_duplicates("variant", keep="first")
    plan = json.loads((B / "exp_plan_frozen.json").read_text())
    w = [52 * mm] + [(PAGE_W - 52 * mm) / 10] * 10

    chosen = test[test["variant"].str.contains("CHOSEN")].iloc[0]
    base = test[test["variant"].str.startswith("v1 (previous)")].iloc[0]
    story = [P("Improving the GPT frame read: experiments", TITLE),
             P("GPT-4.1-mini on Galar capsule frames. Settings chosen on two development videos (31 and 1, first 1,200 "
               "frames each), then frozen and run once on the test frames (video 21, first 2,982 frames, 7 annotated "
               f"episodes). Generated {date.today():%d %b %Y}.", SUB),
             P(notes["summary"], CALLOUT)]

    head = [["Finding episodes reported (GT 7)", f"{int(base['gpt_episodes'])}", f"{int(chosen['gpt_episodes'])}"],
            ["Frames flagged abnormal (GT 11 of 1,594 read)", f"{int(base['flagged_frames'])}", f"{int(chosen['flagged_frames'])}"],
            ["High-severity (P2) episodes reported (GT 3)", f"{int(base['P2_gpt_episodes'])}", f"{int(chosen['P2_gpt_episodes'])}"],
            ["Specificity, any finding (frames)", pc(base["any_spec"]), pc(chosen["any_spec"])],
            ["Section accuracy per frame", pc(base["anatomy_acc"]), pc(chosen["anatomy_acc"])],
            ["GT episodes found with the right finding", f"{int(base['events_found_right_label'])} / 7",
             f"{int(chosen['events_found_right_label'])} / 7"],
            ["Sensitivity, any finding (frames)", pc(base["any_sens"]), pc(chosen["any_sens"])],
            ["Cost on the test frames", f"${base['cost_usd']:.2f}", f"${chosen['cost_usd']:.2f}"]]
    story += [P("Before and after, test video 21", H1),
              table(head, ["Quantity", "Before (v1 prompt)", "After (chosen setup)"],
                    widths=[92 * mm, (PAGE_W - 92 * mm) / 2, (PAGE_W - 92 * mm) / 2]),
              P("Chosen setup = prompt v2 (describe first, rate the view, explicit look-alikes) + colour change-point "
                "anatomy + anatomical plausibility filter. Everything else on this page is the same pipeline: p10 blur "
                "gate, whash de-duplication, the same event grouping (gap 3 rows) and the same GT report template.", SMALL)]

    story += [CondPageBreak(60 * mm), P("1  How the experiments were run", H1),
              *bullets([
                  "<b>No tuning on the test video.</b> Video 21 is the reported test set. Every choice (prompt, "
                  "post-processing, the colour thresholds) was made on two other Galar videos fetched for this purpose "
                  "as JPEG only (33 MB each): video 31 (all gastric in its first 1,200 frames; 10 erosion/ulcer/polyp "
                  "episodes) and video 1 (pylorus at row 625; 6 angiectasia episodes). The plan was written to "
                  "<i>outputs/benchmarks/exp_plan_frozen.json</i> before the first new call on video 21.",
                  "<b>Same scoring for every variant.</b> Each variant's per-frame answers go through the same "
                  "propagation (near-duplicates inherit, blurry frames unseen), event grouping and report template as "
                  "the annotations. 'Found' = GT episodes with a GPT frame of the same finding inside them; "
                  "'Real' = GPT episodes that overlap a GT episode of the same finding (+/-3 rows).",
                  "<b>Batching does not affect the answers.</b> Each call is independent and stateless. These runs "
                  "were sent online (8 in parallel); per-frame calls never see neighbouring frames whatever the "
                  "transport, which is why temporal context was tested explicitly (window calls, temporal findings "
                  "read, verifier with neighbours, colour change point).",
              ])]

    story += [CondPageBreak(90 * mm), P("2  Test results: all variants (video 21)", H1),
              table(rows_of(test[COLS + ["gt_events", "gt_abnormal_frames"]]), HEAD, widths=w, font=CELL_S),
              P("Found = GT episodes found with the right finding (of 7). Eps = finding episodes GPT reports. Real = of "
                "those, how many match a GT episode. Flag = frames flagged / GT abnormal frames among the 1,594 read. "
                "Sens / Spec / PPV = any-finding frame level. P2 eps = high-severity episodes reported (GT 3). "
                "Anat. = section accuracy per read frame. cp = colour change-point anatomy; plaus = plausibility filter.",
                SMALL),
              *fig(fig_variants(test, 7, 11, "exp_variants_v21"), 172 * mm)]

    story += [CondPageBreak(100 * mm), P("3  What each experiment did", H1), *bullets(notes["experiments"])]

    story += [CondPageBreak(90 * mm), P("4  Anatomy", H1), P(notes["anatomy"]),
              *fig(fig_colour([(1, "v1p1200_gpt-4.1-mini_galar_blurp10"), (31, "v31p1200_gpt-4.1-mini_galar_blurp10"),
                              (21, "v21p2982_gpt-4.1-mini_galar_blurp10")], "exp_colour"), 172 * mm),
              *fig(fig_tracks(21, 2982, [
                  ("GPT per frame (v2)", "v21p2982_galarml_v2", None),
                  ("+ window majority 15", "v21p2982_galarml_v2", {"anatomy": "window", "anatomy_window": 15}),
                  ("window calls (8 frames)", "v21p2982_galarml_v2", {"anatomy_source": "v21p2982_anatw8s4"}),
                  ("colour change point", "v21p2982_galarml_v2", {"anatomy": "colour_cp"}),
              ], "exp_tracks_v21"), 172 * mm)]

    m_ch = _metrics("v21p2982_galarml_v2", chosen["variant"])
    story += [CondPageBreak(110 * mm), P("5  The two reports (same template), test video 21", H1),
              KeepTogether([P("Ground truth", H2), _box(m_ch["reports"]["gt"])]),
              Spacer(1, 4), KeepTogether([P("GPT, chosen setup", H2), _box(m_ch["reports"]["gpt"])])]

    story += [CondPageBreak(90 * mm), P("6  Development results (videos 31 and 1)", H1),
              table(rows_of(dev[COLS + ["gt_events", "gt_abnormal_frames"]]), HEAD, widths=w, font=CELL_S),
              P("Few-shot runs use reference frames from the other development video (E1 scored on video 31, E31 on "
                "video 1); the test run uses both sets. P2 eps is blank where it was not tabulated.", SMALL)]

    story += [CondPageBreak(60 * mm), P("7  Conclusions", H1), *bullets(notes["findings"]),
              P("Caveats", H2), *bullets(notes["caveats"]), P("Next", H2), *bullets(notes["next"])]

    doc = SimpleDocTemplate(str(out), leftMargin=16 * mm, rightMargin=16 * mm, topMargin=16 * mm, bottomMargin=16 * mm,
                            title="Galar GPT pipeline experiments", author="galar_bench")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    print(build(json.loads(a.notes.read_text()), a.out))


if __name__ == "__main__":
    main()
