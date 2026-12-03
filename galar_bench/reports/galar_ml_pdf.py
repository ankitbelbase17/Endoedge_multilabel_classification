"""PDF: ground-truth numbers vs GPT numbers for the Galar multi-finding frame read (Approach 1b).

    python -m galar_bench.reports.galar_ml_pdf --run v21p2982_gpt-4.1-mini_galarml_blurp10 \
        --compare v21p2982_gpt-4.1-mini_galar_blurp10 --notes outputs/benchmarks/galarml_v21p2982_notes.json \
        --out reports/Galar_GT_vs_GPT_v21_partial.pdf

Numbers come from <run>/eval/metrics.json (eval/galar_ml_metrics.py); interpretation from the notes JSON.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import CondPageBreak, Preformatted, SimpleDocTemplate, Spacer

from galar_bench import config, taxonomy
from galar_bench.data.galar_labels import load_video
from galar_bench.reports.dataset_pdf import CALLOUT, H1, H2, PAGE_W, SMALL, SUB, TITLE, P, bullets, fig, table
from galar_bench.reports.eval_pdf import on_page, pc, report_box
from galar_bench.reports.figures import INK2, SECTION_COLOR, SERIES, SURFACE, _save
from reportlab.lib.styles import ParagraphStyle

MONO = ParagraphStyle("mono", fontName="Courier", fontSize=6.6, leading=8.2)


def n(x, d=0):
    return "-" if x is None else (f"{x:,.{d}f}" if isinstance(x, float) else f"{x:,}")


# ── figures ──────────────────────────────────────────────────────────────────
def fig_counts(per_label: list[dict], name: str) -> Path:
    rows = [r for r in per_label if r["label"] in taxonomy.PATHOLOGIES]
    rows.sort(key=lambda r: (r["gpt_frames_kept"] + r["gt_pos_frames_kept"]))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(7.0, 0.35 * len(rows) + 0.9))
    h = 0.38
    gt_v = [r["gt_pos_frames_kept"] for r in rows]
    pr_v = [r["gpt_frames_kept"] for r in rows]
    ax.barh(y + h / 2, gt_v, h * 0.92, color=SERIES[0], label="ground truth")
    ax.barh(y - h / 2, pr_v, h * 0.92, color=SERIES[1], label="GPT-4.1-mini")
    for yi, g, p in zip(y, gt_v, pr_v, strict=True):
        ax.text(g + 1, yi + h / 2, str(g), va="center", fontsize=6.8, color=INK2)
        ax.text(p + 1, yi - h / 2, str(p), va="center", fontsize=6.8, color=INK2)
    ax.set_yticks(y, [r["label"] for r in rows])
    ax.set_xlabel("frames with the finding, among the frames GPT read")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Frames carrying each finding: annotations vs GPT")
    return _save(fig, name)


def fig_tracks(video: int, max_rows: int | None, run_dir: Path, name: str) -> Path:
    gt = load_video(video)
    if max_rows:
        gt = gt[gt["row"] < max_rows]
    preds = json.loads((run_dir / "predictions.json").read_text())
    fig, ax = plt.subplots(figsize=(7.2, 1.6))
    nn = len(gt)

    def draw(yv, rows, secs, end):
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or secs[i] != secs[start]:
                stop = rows[i] if i < len(rows) else end
                ax.barh(yv, stop - rows[start], left=rows[start], color=SECTION_COLOR[secs[start]], height=0.62,
                        linewidth=0)
                start = i
    draw(0, np.arange(nn), gt["section"].to_numpy(), nn)
    ok = [p for p in preds if p["status"] == "success"]
    draw(1, np.array([p["row"] for p in ok]), [p["section"] for p in ok], nn)
    ax.set_yticks([0, 1], ["ground truth", "GPT (per frame)"])
    ax.invert_yaxis()
    ax.set_xlim(0, nn)
    ax.set_xlabel("stored-frame row")
    ax.grid(axis="y", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=SECTION_COLOR[s]) for s in taxonomy.SECTIONS], taxonomy.SECTIONS,
              ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.55), fontsize=7)
    ax.set_title(f"Video {video}: section per frame, annotations vs GPT", pad=26)
    return _save(fig, name)


def fig_examples(run_dir: Path, picks: list[tuple[int, str]], name: str) -> Path | None:
    preds = {p["galar_frame"]: p for p in json.loads((run_dir / "predictions.json").read_text())}
    picks = [(f, c) for f, c in picks if f in preds]
    if not picks:
        return None
    fig, axes = plt.subplots(1, len(picks), figsize=(1.15 * len(picks), 1.9))
    for ax, (f, cap) in zip(np.atleast_1d(axes), picks, strict=True):
        p = preds[f]
        ax.imshow(Image.open(p["jpeg"]))
        ax.set_axis_off()
        said = ", ".join(f"{d['label']} {d['confidence']:.1f}" for d in p["findings"]) or "none"
        ax.set_title(f"frame {f}\nGPT: {said}\n({p['section']})\nGT: {cap}", fontsize=5.4, color=INK2,
                     fontweight="normal")
    fig.patch.set_facecolor(SURFACE)
    return _save(fig, name)


# ── document ───────────────────────────────────────────────────────────────────
def build(run: str, compare: str | None, notes: dict, out: Path) -> Path:
    run_dir = config.OUTPUT_DIR / "runs" / run
    M = json.loads((run_dir / "eval" / "metrics.json").read_text())
    state = json.loads((run_dir / "run_state.json").read_text())
    video, max_rows = M["video"], M["max_rows"]
    pl = {r["label"]: r for r in M["per_label"]}
    labels_rows = [r for r in M["per_label"] if r["label"] in taxonomy.PATHOLOGIES]
    cov, af, an, st = M["coverage"], M["any_frame"], M["anatomy"], M["study"]["any_frame"]
    gt_events = sum(r["gt_events"] for r in labels_rows)
    gpt_eps = sum(r["gpt_episodes"] for r in labels_rows)
    gpt_eps_ok = sum(r["gpt_episodes_matching_gt"] for r in labels_rows)
    det = sum(r["gt_events_detected"] for r in labels_rows)
    import pandas as pd
    gev = pd.read_csv(run_dir / "eval" / "gt_events.csv")
    flagged_any = int(gev["gpt_labels_on_event"].notna().sum())
    rep = M["reports"]

    story = [P(f"Galar findings: ground truth vs GPT, video {video}", TITLE),
             P(f"{M['model']} reads every frame that survived preprocessing (blur gate '{M['blur']}') and lists the "
               f"report-relevant Galar findings it sees. The same event-grouping and report code is then run on the "
               f"annotations and on GPT's answers. "
               + (f"Partial video: first {max_rows:,} stored frames. " if max_rows else "")
               + f"Generated {date.today():%d %b %Y}.", SUB),
             P(notes.get("summary", ""), CALLOUT)]

    # headline
    def sec_list(rows, key):
        return len({s for r in rows for s in str(r[key]).split(", ") if s and s != "nan"})
    head = [
        ["Frames GPT read (kept after preprocessing)", n(cov["kept"]), n(cov["kept"])],
        ["Frames with any finding, among those read", n(af["gt_abnormal_frames_kept"]), n(af["gpt_abnormal_frames_kept"])],
        ["Finding episodes (consecutive positives, gap 3)", n(gt_events), n(gpt_eps)],
        ["Distinct findings in the study", n(len(st["gt"])), n(len(st["gpt"]))],
        ["Sections with a finding", n(sec_list(labels_rows, "gt_sections")), n(sec_list(labels_rows, "gpt_sections"))],
        ["Highest severity (Saurin)", rep["gt"]["study_saurin_max"], rep["gpt"]["study_saurin_max"]],
        ["P2 episodes / P1 / P0", " / ".join(str(M["tiers"][t]["gt_events"]) for t in ("P2", "P1", "P0")),
         " / ".join(str(M["tiers"][t]["gpt_episodes"]) for t in ("P2", "P1", "P0"))],
        ["Sections seen", ", ".join(an["sections_visited_gt"]), ", ".join(an["sections_visited_gpt"])],
        ["Small-bowel entry (row)", n(an["entry_row_gt"]["small intestine"]), n(an["entry_row_gpt"]["small intestine"])],
    ]
    story += [P("Headline numbers", H1),
              table(head, ["Quantity", "Ground truth", "GPT"], widths=[90 * mm, (PAGE_W - 90 * mm) / 2, (PAGE_W - 90 * mm) / 2])]
    agree = [
        ["GT finding episodes found by GPT with the right finding", f"{det} / {gt_events}"],
        ["GT finding episodes where GPT reported any finding", f"{flagged_any} / {gt_events}"],
        ["GPT episodes that match a GT episode of the same finding", f"{gpt_eps_ok} / {gpt_eps}"],
        ["Frame level, any finding: sensitivity / specificity", f"{pc(af['sensitivity'])} / {pc(af['specificity'])}"],
        ["Frame level, any finding: PPV / NPV", f"{pc(af['ppv'], 1)} / {pc(af['npv'], 1)}"],
        ["Frame accuracy: GPT vs 'call every frame normal'", f"{pc(af['accuracy'], 1)} vs {pc(af['all_normal_baseline_accuracy'], 1)}"],
        ["False-positive frames per 1,000 read", n(af["false_positive_frames_per_1000_kept"])],
        ["Study findings: recall / precision", f"{pc(st['recall'])} / {pc(st['precision'])}"],
        ["(Section, finding) pairs: recall / precision", f"{pc(M['pairs']['gpt_section']['recall'])} / {pc(M['pairs']['gpt_section']['precision'])}"],
        ["Section per frame: accuracy", pc(an["frame_accuracy"])],
        ["Cost / calls / failed", f"${M['cost']['cost_usd']:.2f} / {M['cost']['calls']:,} / {M['cost']['failed']}"],
    ]
    story += [Spacer(1, 5), P("Agreement", H2),
              table(agree, ["Metric", "Value"], widths=[110 * mm, PAGE_W - 110 * mm])]

    # what was asked
    story += [CondPageBreak(70 * mm), P("1  What GPT was asked", H1),
              P(f"One call per kept frame ({cov['kept']:,} of {cov['frames']:,}; {cov['represented']:,} near-duplicates "
                f"inherit the answer of the frame they duplicate; {cov['blurry']:,} blurry frames are never read). "
                "Options are only the fields that appear in the final report: the GI section and the 15 Galar "
                "pathologies. Technical labels (bubbles, dirt, view quality) are not report content and are named "
                "as non-findings. No anatomy is injected into the prompt. Strict JSON schema, temperature 0, seed 7; "
                "the model returns an empty list when it sees nothing."),
              P("System prompt", H2), Preformatted(state["config"]["system"], MONO, maxLineLength=122),
              P("User message (plus the frame)", H2), Preformatted(state["config"]["instruction"], MONO, maxLineLength=122),
              P("Answer format: {\"section\": one of 5, \"findings\": [{\"finding\": one of 15, \"confidence\": 0-1}, ...]}",
                SMALL)]

    # per finding
    story += [CondPageBreak(90 * mm), P("2  Per finding", H1),
              P("Frame columns count only frames GPT read. An episode is a run of positive frames with at most 3 "
                "negative rows inside (same rule as the GT dataset report). 'Found' = at least one frame of the GT "
                "episode carries the same finding in GPT's answers. 'Match' = a GPT episode overlaps a GT episode "
                "of the same finding.")]
    pf_rows = []
    for r in sorted(M["per_label"], key=lambda r: (r["label"] in ("bleeding sign", "_any"), r["tier"], r["label"])):
        lab = "any finding" if r["label"] == "_any" else r["label"]
        pf_rows.append([lab, r["tier"], r["gt_events"], r["gt_pos_frames_kept"], r["gt_sections"] if str(r["gt_sections"]) != "nan" else "-",
                        r["gpt_frames_kept"], r["gpt_episodes"], r["frame_tp"],
                        f"{r['gt_events_detected']}/{r['gt_events']}" if r["gt_events"] else "-",
                        f"{r['gpt_episodes_matching_gt']}/{r['gpt_episodes']}", str(r["gpt_sections"]) if str(r["gpt_sections"]) != "nan" else "-"])
    story.append(table(pf_rows, ["Finding", "Tier", "GT episodes", "GT frames", "GT sections", "GPT frames",
                                 "GPT episodes", "Frames agree", "GT found", "GPT match", "GPT sections"],
                       widths=[22 * mm, 9 * mm, 13 * mm, 12 * mm, 24 * mm, 13 * mm, 14 * mm, 13 * mm, 13 * mm, 14 * mm,
                               PAGE_W - 147 * mm]))
    story += fig(fig_counts(M["per_label"], f"gml_counts_v{video}"), width=PAGE_W * 0.85,
                 caption="Figure 1. Frames carrying each finding among the frames GPT read.")
    tier_rows = [[t, M["tiers"][t]["gt_events"], M["tiers"][t]["detected"], pc(M["tiers"][t]["event_recall"]),
                  M["tiers"][t]["gpt_episodes"], M["tiers"][t]["gpt_false_episodes"]] for t in ("P2", "P1", "P0")]
    story += [CondPageBreak(30 * mm), P("By severity (Saurin tier)", H2),
              table(tier_rows, ["Tier", "GT episodes", "Found by GPT (right finding)", "Recall", "GPT episodes",
                                "GPT episodes not in GT"], widths=[14 * mm] + [(PAGE_W - 14 * mm) / 5] * 5)]
    ev_rows = [[r.label, r.saurin, f"{r.start_frame:,}-{r.end_frame:,}", r.n_pos_frames, "yes" if r.seen_by_model else "no",
                r.gpt_labels_on_event if isinstance(r.gpt_labels_on_event, str) else "nothing"] for r in gev.itertuples()]
    story += [P("Each ground-truth episode and what GPT said on its frames", H2),
              table(ev_rows, ["GT finding", "Tier", "Galar frames", "Positive frames", "Read by GPT", "GPT findings on those frames"],
                    widths=[28 * mm, 10 * mm, 28 * mm, 22 * mm, 20 * mm, PAGE_W - 108 * mm])]

    # anatomy
    story += [CondPageBreak(80 * mm), P("3  Anatomy", H1)]
    story += fig(fig_tracks(video, max_rows, run_dir, f"gml_tracks_v{video}"), width=PAGE_W,
                 caption="Figure 2. Galar section per stored frame (top) and GPT's section for each frame it read (bottom).")
    conf = an["confusion"]
    c_rows = [[g, *[conf[g][p] for p in taxonomy.SECTIONS], an["per_section"][g]["gt_kept_frames"],
               pc(an["per_section"][g]["recall"])] for g in taxonomy.SECTIONS if an["per_section"][g]["gt_kept_frames"]]
    story.append(table(c_rows, ["GT \\ GPT", *taxonomy.SECTIONS, "GT frames", "Recall"],
                       widths=[26 * mm] + [(PAGE_W - 70 * mm) / 5] * 5 + [22 * mm, 22 * mm]))
    story.append(P("Entry rows (GT / GPT; GPT entry = first read frame whose next-15 majority is that section): "
                   + "; ".join(f"{s} {n(an['entry_row_gt'][s])} / {n(an['entry_row_gpt'][s])}" for s in taxonomy.SECTIONS)
                   + ".", SMALL))

    # reports
    story += [CondPageBreak(90 * mm), P("4  The two reports (same template, same code)", H1), P("From the annotations", H2),
              report_box([(s["section"].title(), s["lines"]) for s in rep["gt"]["sections"]], rep["gt"]["impression"], None),
              CondPageBreak(80 * mm), P("From GPT's frame answers", H2),
              report_box([(s["section"].title(), s["lines"]) for s in rep["gpt"]["sections"]], rep["gpt"]["impression"], None)]

    # examples
    picks = [tuple(x) for x in notes.get("examples", [])]
    if picks:
        story += [CondPageBreak(70 * mm), P("5  What GPT's findings look like", H1)]
        story += fig(fig_examples(run_dir, picks, f"gml_examples_v{video}"), width=PAGE_W,
                     caption=notes.get("examples_caption", "Frames, GPT's answer with confidence, and the annotation."))

    # comparison with the repo prompt
    if compare:
        cdir = config.OUTPUT_DIR / "runs" / compare
        C = json.loads((cdir / "eval" / "metrics.json").read_text())
        e = C["R4_evidence"]
        cmp_rows = [
            ["Frames flagged abnormal (of 1,594 read)", n(e["flagged_frames"]), n(af["gpt_abnormal_frames_kept"])],
            ["'Foreign body' frames", n(e["predicted_finding_types"].get("foreign_body", 0)), n(pl.get("foreign body", {}).get("gpt_frames_kept", 0))],
            ["GT episodes flagged as any finding", pc(e["event_recall"]["all"]["flagged_any"]), pc(flagged_any / gt_events)],
            ["GT episodes flagged with the right finding", pc(e["event_recall"]["all"]["flagged_type"]), pc(det / gt_events)],
            ["Section accuracy per frame", pc(C["R1_anatomy"]["frame_section_accuracy"]), pc(an["frame_accuracy"])],
            ["Cost of the frame calls", f"${C['R5_cost']['cost_usd']:.2f} (whole pipeline)", f"${M['cost']['cost_usd']:.2f}"],
        ]
        story += [CondPageBreak(60 * mm), P("6  Compared with the repo prompt on the same frames", H1),
                  P("The repo frame-analysis call (one finding_type per frame, told the predicted landmark) from the "
                    "earlier smoke run, variant B, on exactly the same kept frames."),
                  table(cmp_rows, ["", "Repo prompt (one type)", "Galar options (multi)"],
                        widths=[80 * mm, (PAGE_W - 80 * mm) / 2, (PAGE_W - 80 * mm) / 2])]

    story += [CondPageBreak(50 * mm), P("7  What this shows", H1)]
    story += bullets(notes.get("findings", []))
    story += [P("Caveats", H2)] + bullets(notes.get("caveats", []), SMALL)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                            bottomMargin=16 * mm, title=f"Galar GT vs GPT, video {video}")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--compare", default=None)
    ap.add_argument("--notes", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    notes = json.loads(a.notes.read_text(encoding="utf-8")) if a.notes else {}
    print(build(a.run, a.compare, notes, a.out))


if __name__ == "__main__":
    main()
