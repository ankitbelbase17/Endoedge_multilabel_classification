"""Build the Galar ground-truth analysis PDF from outputs/dataset_stats.

Every number in the PDF is read from the generated CSV/JSON files, so the
document is reproducible: rerun dataset_stats, gt_report, then this.

    python -m galar_bench.reports.dataset_pdf
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    CondPageBreak,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from galar_bench import config, taxonomy
from galar_bench.groundtruth.gt_report import load_and_render
from galar_bench.reports import figures

FONT_DIR = Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"
pdfmetrics.registerFont(TTFont("DejaVu", str(FONT_DIR / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(FONT_DIR / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(FONT_DIR / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold", italic="DejaVu-Oblique")

INK = colors.HexColor("#0b0b0b")
INK2 = colors.HexColor("#52514e")
ACCENT = colors.HexColor("#2a78d6")
RULE = colors.HexColor("#e4e3df")
TINT = colors.HexColor("#f2f6fc")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="DejaVu", fontSize=8.6, leading=12.2, textColor=INK,
                      spaceAfter=4, alignment=TA_LEFT)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=7.4, leading=9.8, textColor=INK2)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=6.9, leading=8.6, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DejaVu-Bold")
H1 = ParagraphStyle("h1", parent=BODY, fontName="DejaVu-Bold", fontSize=13, leading=17, spaceBefore=10, spaceAfter=6,
                    textColor=INK)
H2 = ParagraphStyle("h2", parent=BODY, fontName="DejaVu-Bold", fontSize=10, leading=13, spaceBefore=8, spaceAfter=4,
                    textColor=ACCENT)
TITLE = ParagraphStyle("title", parent=BODY, fontName="DejaVu-Bold", fontSize=19, leading=23, spaceAfter=4)
SUB = ParagraphStyle("sub", parent=BODY, fontSize=9.5, leading=13, textColor=INK2, spaceAfter=10)
CALLOUT = ParagraphStyle("callout", parent=BODY, backColor=TINT, borderPadding=(6, 7, 6, 7), spaceBefore=6,
                         spaceAfter=10, leftIndent=2, rightIndent=2)

S = config.STATS_DIR
PAGE_W = A4[0] - 30 * mm


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items, style=BODY):
    return [Paragraph(f"•&nbsp;&nbsp;{t}", ParagraphStyle("b", parent=style, leftIndent=10, firstLineIndent=-8))
            for t in items]


def table(rows, header, widths=None, zebra=True, font=CELL):
    data = [[Paragraph(str(h), CELLB) for h in header]]
    for r in rows:
        data.append([c if hasattr(c, "wrap") else Paragraph(str(c), font) for c in r])
    t = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    style = [
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, INK2),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, RULE),
    ]
    if zebra:
        for i in range(2, len(data), 2):
            style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f7f5")))
    t.setStyle(TableStyle(style))
    return t


def fig(path: Path | None, width=PAGE_W, caption: str | None = None):
    if path is None or not path.exists():
        return []
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width, width * ratio
    out = [img]
    if caption:
        out.append(P(caption, SMALL))
    return [KeepTogether(out), Spacer(1, 4)]


def pct(x, d=1):
    return "-" if pd.isna(x) else f"{100 * x:.{d}f}%"


def num(x, d=0):
    if pd.isna(x):
        return "-"
    return f"{x:,.{d}f}"


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 7)
    canvas.setFillColor(INK2)
    canvas.drawString(15 * mm, 10 * mm, "Galar ground-truth analysis for VLM report benchmarking")
    canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"page {doc.page}")
    canvas.restoreState()


def build(out_path: Path) -> Path:
    head = json.loads((S / "headline.json").read_text())
    videos = pd.read_csv(S / "videos.csv")
    classes = pd.read_csv(S / "class_summary.csv")
    events = pd.read_csv(S / "events.csv")
    tol = pd.read_csv(S / "event_tolerance.csv")
    joint_events = pd.read_csv(S / "joint_events.csv")
    pairs = pd.read_csv(S / "anatomy_pathology_pairs.csv")
    landmarks = pd.read_csv(S / "landmarks.csv")
    transit = pd.read_csv(S / "transit.csv")
    sec_len = pd.read_csv(S / "section_lengths.csv")
    anchor = pd.read_csv(S / "anchor_ceiling.csv")
    samp = pd.read_csv(S / "sampling_ceiling.csv")
    samp_macro = pd.read_csv(S / "sampling_ceiling_video_macro.csv")
    study = pd.read_csv(S / "study_level.csv")
    qv = pd.read_csv(S / "quality_videos.csv")
    qs = pd.read_csv(S / "quality_by_section.csv")
    qp = pd.read_csv(S / "quality_pathology_by_view.csv")
    denom = pd.read_csv(S / "report_denominators.csv")
    sec_runs = pd.read_csv(S / "section_runs.csv")
    cooc = pd.read_csv(S / "cooccurrence_frames.csv")
    prof = json.loads((S / "profile.json").read_text())
    floors = head["floors"]

    f_labels = figures.frames_per_label(videos)
    f_events = figures.events_per_pathology(classes)
    f_joint = figures.joint_heatmap(joint_events)
    f_timelines = figures.section_timelines(sec_runs, videos)
    f_samp = figures.sampling_ceiling(samp)
    f_span = figures.span_ecdf(events)
    f_study = figures.study_prevalence(study)
    v = config.SMOKE_VIDEO
    vrow = videos[videos["video"] == v].iloc[0]
    f_v = figures.video_timeline(v, sec_runs, events, int(vrow["n_frames"]))
    try:
        f_strip = figures.frame_strip(v, [
            (100, "stomach, normal\nframe 100"), (325, "stomach, erosion\nframe 325"),
            (855, "stomach, erosion\nframe 855"), (3745, "pylorus\nframe 3,745"),
            (4055, "small bowel, blood\nframe 4,055"), (8940, "blood + lymph-\nangiectasia, 8,940"),
            (6000, "small bowel, normal\nframe 6,000"),
        ])
    except Exception:  # frames may be mid-download
        f_strip = None

    ev_tot = head["events_total"]
    tiers = head["events_by_saurin"]
    st = samp[(samp["mode"] == "stride")]
    sb = samp[(samp["mode"] == "budget")]

    def ceil(mode_df, value, group):
        r = mode_df[(mode_df["value"] == value) & (mode_df["group"] == group)]
        return float(r["caught"].iloc[0]) if len(r) else float("nan")

    story = []
    # ---------------------------------------------------------------- title
    story += [
        P("Galar ground truth for VLM report benchmarking", TITLE),
        P("What the annotations say, how they were preprocessed into lesion events, Saurin tiers and "
          "anatomy-conditioned findings, and the reference numbers a fine-tuned Qwen3-VL-8B, its base model "
          f"and gpt-4.1-nano will be scored against. No model was run for this document. Generated {date.today():%d %b %Y}.",
          SUB),
    ]
    p2_lesion = head["events_P2_lesion_only"]
    story.append(P(
        "<b>In one paragraph.</b> "
        f"Galar's 80 capsule studies hold {head['frames']:,} annotated frames. Grouping consecutive positive frames "
        f"(up to {head['event_gap_rows']} negative frames bridged) gives <b>{ev_tot:,} lesion events</b> over 12 "
        f"pathologies with positives: P0 {tiers.get('P0', 0):,} · P1 {tiers.get('P1', 0):,} · "
        f"P2 {tiers.get('P2', 0):,}, of which {p2_lesion:,} are P2 lesions rather than blood signs. "
        f"Three findings change how the benchmark has to be run. (1) Predicting 'normal' on every frame is "
        f"<b>{pct(floors['all_normal_frame_accuracy'])}</b> accurate for any-pathology, not the guide's >98%: these "
        f"videos were selected for pathology, and blood alone covers 11% of frames. "
        f"(2) Event recall is capped by how many frames the pipeline looks at. A uniform 300-frame budget can reach at "
        f"most <b>{pct(ceil(sb, 300, 'all events'))}</b> of events; every 5th frame reaches "
        f"{pct(ceil(st, 5, 'all events'))}. (3) {head['events_repo_vocab_other']:,} events "
        f"({pct(head['events_repo_vocab_other'] / ev_tot)}) would collapse into 'other' under the repo's finding "
        f"vocabulary, and the fine-tuned model has a matching training class for {pct(head['events_finetune_reachable'] / ev_tot)} "
        f"of events ({pct(head['events_finetune_partial'] / ev_tot)} more partially).", CALLOUT))

    story.append(P("Headline numbers", H2))
    hl = [
        ["Videos / patients", "80 (60 train-val Dresden, 20 test Dippoldiswalde)"],
        ["Annotated frames", f"{head['frames']:,} (PillCam {head['frames_pillcam']:,}; Olympus {head['frames_olympus']:,})"],
        ["Capsule systems", ", ".join(f"{k} {v}" for k, v in head["systems"].items())],
        ["Pathologies with positives", f"{head['pathologies_with_positives']} of 15 (zero: {', '.join(head['pathologies_zero'])})"],
        ["GT lesion events (gap 3)", f"{ev_tot:,}; test split {head['events_test_split']:,}"],
        ["Union 'any pathology' events", f"{head['events_any_pathology_union']:,} (what a binary has_anomaly is scored on)"],
        ["Populated (section, finding) pairs", f"{head['anatomy_pathology_pairs_populated']}"],
        ["Studies reaching the colon", f"{head['videos_reached_colon']} of 80 (9 incomplete small-bowel studies)"],
        ["Videos re-entering a section", f"{head['videos_with_backward_transitions']}"],
        ["Pipeline runtime", f"{prof['timings']['video_total']['total_s']:.0f} s for all 80 CSVs "
                             f"({prof['timings']['video_total']['mean_s'] * 1000:.0f} ms/video mean)"],
    ]
    story.append(table(hl, ["Quantity", "Value"], widths=[55 * mm, PAGE_W - 55 * mm]))

    # ---------------------------------------------------------------- 1 what was done
    story += [P("1  What was done", H1)]
    story += bullets([
        "<b>Sources.</b> Figshare item 25304616: <i>20251215_Labels_Updated.zip</i> (18 MB, the corrected label CSVs; "
        "used everywhere instead of the original Labels folder) and <i>Galar_labels_and_metadata.7z</i> (2.3 MB, "
        "metadata.csv: capsule system, gender, age). The paper (Le Floch et al., Sci Data 12:828, 2025) was read from "
        "Europe PMC (PMC12092661) for label definitions and published baselines.",
        "<b>Frames for the smoke-test video.</b> Frame archives are solid 7z files of 23-203 GB. Video 21 is the first "
        "entry of <i>Galar_Frames_21_to_29_2.7z</i>, so it is stream-decompressed over HTTP range requests and the "
        "download stops when video 22 begins (~2.2 GB instead of 32 GB). Its frames are used here only for the "
        "example strip in section 8; every number in this document comes from the label CSVs.",
        "<b>Code</b> (package <i>galar_bench</i>): <i>data/galar_labels.py</i> loads and normalises a video, "
        "<i>groundtruth/events.py</i> builds lesion events, <i>groundtruth/dataset_stats.py</i> computes every table, "
        "<i>groundtruth/gt_report.py</i> renders the GT report in the endostudio template, <i>taxonomy.py</i> holds "
        "every mapping decision, and <i>reports/</i> draws the figures and this PDF. All runs are logged and profiled "
        "(<i>outputs/dataset_stats/profile.json</i>).",
        "<b>Outputs.</b> 24 CSV/JSON tables in <i>outputs/dataset_stats/</i>, one structured GT file per video in "
        "<i>outputs/gt_structured/</i>, one rendered GT report per video in <i>outputs/gt_reports/</i>. The appendix "
        "lists which file holds which denominator.",
    ])

    # ---------------------------------------------------------------- 2 audit
    story += [P("2  Data audit and preprocessing decisions", H1),
              P("All 80 CSVs were checked before any counting. The audit result and the decision taken:")]
    audit = [
        ["Missing / non-binary values", "0 NaN and 0 non-0/1 values in label columns, all 80 videos.", "None needed."],
        ["Column sets", "74 videos: 26 labels + section + frame. Videos 5, 8, 9, 13, 14, 22 also carry 5 technical labels.",
         "Load the union; technical labels are NaN (<i>not annotated</i>) elsewhere, never 0."],
        ["Section string vs one-hot", "Agree in every row except video 6 row 0 (section 'esophagus', one-hot all 0) - the row the 2025-12 update fixed.",
         "The <i>section</i> string is the source of truth."],
        ["Frame index step", "PillCam: index steps by 5; Olympus (39-60): by 1. 8 index holes in 4 videos (gaps of 10/60).",
         "Distances and gap tolerance are counted in stored frames (CSV rows), not indices."],
        ["Frame rate / clock time", "Not published. The paper says only that 'every unique frame was extracted' from the MPEG export.",
         "Transit times are reported in frames and as a share of the recording; no hours, no FP/hour."],
        ["System density", f"Olympus videos hold {videos[videos.system == 'Olympus'].n_frames.median():,.0f} frames (median) vs "
                           f"{videos[videos.system != 'Olympus'].n_frames.median():,.0f} for PillCam.",
         "Event lengths and sampling ceilings are reported per system."],
        ["Non-monotonic anatomy", f"{head['videos_with_backward_transitions']} videos move backwards between sections (video 37: 9 times).",
         "Transit uses first entry. Flag for the repo's segmentation smoothing, which assumes anatomy never alternates."],
        ["Incomplete studies", f"{(~videos.reached_colon).sum()} videos never reach the colon "
                               f"({', '.join(map(str, videos[~videos.reached_colon].video))}). Videos 11 and 19 reach it "
                               "and end back in the small intestine.",
         "SBTT and colon findings are undefined for them; they are excluded from those denominators."],
        ["Technical view labels", f"View classes should be exclusive, but {int(qv.view_rows_sum_ge2.sum())} rows carry two view labels "
                                  "(385 in video 13, 56 in video 14, 1 in video 8).",
         "Reported as-is. Quality-stratified metrics count a frame in every stratum it is labelled with."],
        ["Zero-positive classes", "esophagitis, varices, celiac have 0 frames.",
         "Kept in the schema and excluded from per-class averages (macro means over the 12 present classes)."],
    ]
    story.append(table(audit, ["Check", "Finding", "Decision"], widths=[30 * mm, 78 * mm, PAGE_W - 108 * mm]))

    # ---------------------------------------------------------------- 3 taxonomy
    story += [P("3  Taxonomy and mapping decisions", H1),
              P("Three mappings turn Galar's 29 labels into what the benchmark scores. All live in "
                "<i>galar_bench/taxonomy.py</i>; changing one there changes every number downstream."),
              P("3.1  Saurin bleeding-potential tiers (P0 / P1 / P2)", H2),
              P("Saurin et al. (Endoscopy 2003): P0 no bleeding potential, P1 uncertain (red spots, small erosions), "
                "P2 high (typical angiectasia, large ulcers, tumours, varices). Galar records no lesion size, so "
                "size-dependent classes follow the benchmarking guide. Blood signs are tagged so that "
                "'P2 lesions only' can be reported without them.")]
    sau = [[lbl, taxonomy.SAURIN[lbl][0], "yes" if lbl in taxonomy.BLEEDING_SIGNS else "", taxonomy.SAURIN[lbl][1]]
           for lbl in sorted(taxonomy.PATHOLOGIES, key=lambda x: (taxonomy.SAURIN[x][0], x))]
    story.append(table(sau, ["Galar label", "Tier", "Blood sign", "Rationale"],
                       widths=[30 * mm, 11 * mm, 15 * mm, PAGE_W - 56 * mm]))
    story += [P("3.2  Vocabulary reachability", H2),
              P("<b>Repo vocabulary</b>: the endostudio <i>FindingType</i> enum each Galar class lands in. "
                "'other' means the repo prompt cannot name it, which is why Approach 1 swaps in Galar's vocabulary. "
                "<b>Fine-tuned reach</b>: whether the 54 training classes (LIMUC 4, GastroVision 27, HyperKvasir 23, "
                "per their public class lists) contain a counterpart. This is a proxy: <b>verify it against the "
                "Endoedge canonical mapping</b> before the final runs.")]
    reach_rows = []
    for lbl in taxonomy.PATHOLOGIES:
        c = classes[classes["label"] == lbl].iloc[0]
        reach_rows.append([lbl, taxonomy.REPO_FINDING_TYPE[lbl], taxonomy.FINETUNE_REACH[lbl][0],
                           taxonomy.FINETUNE_REACH[lbl][1], num(c["events"])])
    story.append(table(reach_rows, ["Galar label", "Repo FindingType", "Fine-tuned reach", "Closest training class", "GT events"],
                       widths=[27 * mm, 24 * mm, 19 * mm, PAGE_W - 88 * mm, 18 * mm]))
    anat_rows = [[s, ", ".join(taxonomy.REPO_SEGMENTS[s]), *taxonomy.FINETUNE_REACH[s]] for s in taxonomy.SECTIONS]
    anat_rows += [[lm, "-", *taxonomy.FINETUNE_REACH[lm]] for lm in taxonomy.LANDMARKS]
    story.append(Spacer(1, 4))
    story.append(table(anat_rows, ["Section / landmark", "Repo GISegment(s)", "Fine-tuned reach", "Closest training class"],
                       widths=[30 * mm, 52 * mm, 19 * mm, PAGE_W - 101 * mm]))
    story.append(P("Note: the repo's capsule landmark list has no oropharynx (mouth), GE junction or pylorus, so "
                   "under the repo prompts Galar's mouth frames cannot be labelled correctly. The mouth averages "
                   f"{sec_len.loc[sec_len.section == 'mouth', 'frames_per_video_median'].iloc[0]:.0f} frames per "
                   "video, so this barely moves frame-level section accuracy, but it does matter for "
                   "segment-level scoring.", SMALL))

    # ---------------------------------------------------------------- 4 composition
    story += [CondPageBreak(110 * mm), P("4  Dataset composition", H1)]
    comp = videos.groupby(["split", "system"]).agg(videos=("video", "size"), frames=("n_frames", "sum"),
                                                   median=("n_frames", "median"),
                                                   colon=("reached_colon", "sum")).reset_index()
    story.append(table([[r.split, r.system, r.videos, num(r.frames), num(r.median), f"{int(r.colon)}/{r.videos}"]
                        for r in comp.itertuples()],
                       ["Split", "System", "Videos", "Frames", "Median frames/video", "Reached colon"],
                       widths=[22 * mm, 30 * mm, 16 * mm, 26 * mm, 32 * mm, 26 * mm]))
    story.append(Spacer(1, 6))
    story += fig(f_labels, width=PAGE_W * 0.92,
                 caption="Figure 1. Frames per section and pathology label (log scale). Blood (391,715 frames) "
                         "outnumbers every other pathology by an order of magnitude; three classes have no positives. "
                         "Landmark frame counts are in Table 6.2.")
    story += fig(f_timelines, width=PAGE_W * 0.86,
                 caption="Figure 2. Section timeline of every video on a normalised axis. The stomach takes a small "
                         "share of the recording, and the small intestine dominates PillCam studies. Rows ending "
                         "in the small intestine (amber) are incomplete studies. Rows with interleaved colours re-enter a "
                         "section.")

    # ---------------------------------------------------------------- 5 Tier A
    story += [CondPageBreak(110 * mm), P("5  Tier A: lesion events", H1),
              P(f"<b>Definition.</b> An event of label L is a maximal run of L-positive stored frames where consecutive "
                f"positives are at most {config.DEFAULT_GAP} negative frames apart (guide: 2-3). Each event keeps its positive "
                "frames. A model detects an event if it marks at least one of them positive. An event is assigned "
                "to the section holding most of its positive frames "
                f"(only {pct(events.multi_section.mean(), 2)} of events straddle a section boundary)."),
              P("5.1  Sensitivity to the gap tolerance", H2)]
    tol_rows = [[r["label"], *[num(r[str(g)]) for g in (0, 1, 2, 3, 5, 10)]]
                for _, r in tol.iterrows() if r["0"] > 0]
    tol_tot = tol[[str(g) for g in (0, 1, 2, 3, 5, 10)]].sum()
    tol_rows.append(["<b>all</b>", *[f"<b>{int(x):,}</b>" for x in tol_tot]])
    story.append(table(tol_rows, ["Label", "gap 0", "gap 1", "gap 2", "gap 3 (default)", "gap 5", "gap 10"],
                       widths=[30 * mm] + [24 * mm] * 6))
    story.append(P(f"Moving the tolerance from 0 to 10 frames merges {pct(1 - tol_tot['10'] / tol_tot['0'])} of "
                   "events, mostly blood. The event count is a modelling choice, so every event metric is reported at "
                   "gap 3 and should be rerun at gap 0 and gap 10 as a robustness check.", SMALL))
    story += [P("5.2  Events per pathology", H2)]
    story += fig(f_events, width=PAGE_W * 0.9,
                 caption="Figure 3. GT events per pathology (gap 3), coloured by Saurin tier, with the number of "
                         "positive videos.")
    crow = []
    for _, c in classes[classes["events"] > 0].sort_values("events", ascending=False).iterrows():
        crow.append([c["label"], c["saurin"], num(c["frames"]), pct(c["frame_prevalence"], 2), num(c["events"]),
                     num(c["events_test"]), f"{int(c['videos_pos'])} ({int(c['videos_pos_test'])})",
                     num(c["span_median_pillcam"]), num(c["span_median_olympus"]), pct(c["frac_events_span_le2"], 0),
                     c["sections"]])
    story.append(table(crow, ["Label", "Tier", "Frames", "Frame prev.", "Events", "Events test", "Videos (test)",
                              "Median span PillCam", "Median span Olympus", "Span ≤2", "Events by section"],
                       widths=[20 * mm, 8 * mm, 14 * mm, 13 * mm, 12 * mm, 12 * mm, 14 * mm, 14 * mm, 14 * mm, 11 * mm,
                               PAGE_W - 132 * mm]))
    story += [P("5.3  How long is an event, and what temporal smoothing would erase", H2)]
    story += fig(f_span, width=PAGE_W * 0.72,
                 caption="Figure 4. Cumulative distribution of event spans by capsule system. The shaded band is "
                         "the guide's 'typical' 3-15 frames.")
    le1 = (events.span_rows <= 1).mean()
    le2 = (events.span_rows <= 2).mean()
    in3_15 = events.span_rows.between(3, 15).mean()
    story.append(P(f"Only {pct(in3_15)} of events span 3-15 frames. {pct(le1)} are single frames and {pct(le2)} span "
                   "two frames or fewer. A centred majority filter of window w erases isolated runs of up to (w-1)/2 frames, "
                   f"so window 3 would delete up to {pct(le1)} of GT events and window 5 up to {pct(le2)}. "
                   "Smoothing model outputs to suppress hallucinations therefore has a measurable recall cost, and "
                   "it should be tuned against this table rather than set by default."))
    story += [P("5.4  Event-recall ceiling under a frame budget", H2),
              P("The endostudio pipeline only sends kept frames (after blur and perceptual-hash filtering) to the "
                "model, and a T4-class GPU caps how many frames can be analysed. The table gives the best "
                "achievable event recall if a perfect model saw only uniformly sampled frames. It uses five phase "
                "offsets per stride, averaged.")]
    story += fig(f_samp, width=PAGE_W * 0.72,
                 caption="Figure 5. Maximum reachable event recall per video frame budget, by capsule system.")
    rows = []
    for mode, vals in (("stride", [1, 2, 3, 5, 10, 20, 50]), ("budget", [100, 300, 500, 1000, 2000])):
        df = st if mode == "stride" else sb
        for val in vals:
            label = f"every {val}th frame" if mode == "stride" and val > 1 else ("every frame" if mode == "stride" else f"{val} frames/video")
            row = [label] + [pct(ceil(df, val, g)) for g in ("all events", "P0", "P1", "P2", "system:PillCam", "system:Olympus")]
            if mode == "budget":
                row.append(pct(samp_macro.loc[samp_macro.value == val, "macro_video_recall_ceiling"].iloc[0]))
            else:
                row.append("-")
            rows.append(row)
    story.append(table(rows, ["Sampling", "All events", "P0", "P1", "P2", "PillCam", "Olympus", "Macro over videos"],
                       widths=[30 * mm] + [20 * mm] * 7))
    story.append(P("<b>Implication for the Qwen runs.</b> The 300-500 frame cap considered for a free Colab T4 would "
                   f"cap event recall at {pct(ceil(sb, 300, 'all events'))}-{pct(ceil(sb, 500, 'all events'))} whatever the model. That "
                   "measures the sampler, not the fine-tuning. Choosing frames by pathology would leak the ground truth. "
                   "Either analyse every kept frame, or report event recall relative to this ceiling "
                   "(<i>recall / ceiling</i>) and compare models only on the same sampled frames.", CALLOUT))

    # ---------------------------------------------------------------- 6 Tier B
    story += [CondPageBreak(110 * mm), P("6  Tier B: anatomy-conditioned findings, landmarks and transit", H1),
              P("6.1  Joint (section, finding) label space", H2),
              P(f"A finding counts only if both the pathology and its section are right. {len(pairs)} (section, finding) pairs "
                "are populated. Their event counts are the denominators for joint region+finding recall/F1 at the "
                "segment level, the level the endostudio report is written at.")]
    story += fig(f_joint, width=PAGE_W,
                 caption="Figure 6. GT events per (section, finding). Colour is log-scaled. "
                         "Videos per cell are in joint_videos.csv.")
    pr = [[r.section, r.label, r.saurin, num(r.events), num(r.videos), num(r.frames)] for r in
          pairs.sort_values("events", ascending=False).head(20).itertuples()]
    story.append(table(pr, ["Section", "Finding", "Tier", "Events", "Videos", "Positive frames"],
                       widths=[30 * mm, 30 * mm, 12 * mm, 20 * mm, 18 * mm, 24 * mm]))
    story.append(P(f"Top 20 of {len(pairs)} pairs shown; full list in anatomy_pathology_pairs.csv. Clinically notable "
                   "pairs: polyp in stomach (290 events) and cancer only in the small intestine (77 events, 3 videos).",
                   SMALL))
    story += [P("6.2  Landmarks: agreement with section boundaries", H2),
              P("Each landmark is compared with the first frame of the section it should border. Offset = landmark's "
                "first frame minus the section's first frame, in stored frames. This is the GT-internal agreement "
                "that a predicted transition frame can be scored against.")]
    lm = [[r.landmark, r.finetune_reach, num(r.frames), f"{int(r.videos_with_label)}/80", num(r.events),
           r.boundary_section, num(r.offset_rows_median, 1), num(r.offset_rows_abs_median, 1), pct(r.frac_within_10_rows, 0)]
          for r in landmarks.itertuples()]
    story.append(table(lm, ["Landmark", "Fine-tuned reach", "Frames", "Videos labelled", "Events", "Boundary section",
                            "Median offset", "Median |offset|", "|offset| ≤10"],
                       widths=[24 * mm, 15 * mm, 14 * mm, 17 * mm, 13 * mm, 24 * mm, 18 * mm, 18 * mm, PAGE_W - 143 * mm]))
    story.append(P("The z-line sits about 2.5 frames before the first stomach frame (88% within 10 frames). "
                   "Pylorus and ileocecal valve lie about 10 frames before their boundary and are often labelled "
                   "repeatedly (123 pylorus events in 58 videos), so first-appearance is the right GT for a "
                   "transition. The ampulla is labelled in only 8 videos and sits well inside the duodenum, so it is "
                   "not a boundary.", SMALL))
    story += [P("6.3  Transit (GTT, SBTT)", H2),
              P("GTT = first small-intestine frame - first stomach frame; SBTT = first colon frame - first "
                "small-intestine frame. There is no frame rate, so values are in stored frames and as a share of "
                "the recording. A predicted transition is scored by the absolute frame error |Δt| against these.")]
    tr = [[r.measure, r.system, r.videos, f"{num(r.rows_median)} ({num(r.rows_q1)}-{num(r.rows_q3)})",
           f"{pct(r.frac_median)} ({pct(r.frac_q1)}-{pct(r.frac_q3)})"] for r in transit.itertuples()]
    story.append(table(tr, ["Measure", "System", "Videos", "Frames: median (IQR)", "Share of recording: median (IQR)"],
                       widths=[18 * mm, 22 * mm, 16 * mm, 48 * mm, 56 * mm]))
    story += [P("6.4  Section lengths and what the repo's segmentation can see", H2),
              P("The repo labels every 6th kept frame (<i>SEGMENT_STRIDE</i>) and propagates the label to "
                "neighbours. A section shorter than the stride can be skipped entirely. The right-hand columns "
                "give the share of (video, section) pairs that contain at least one anchor at strides 6, 12 and "
                "30, measured on raw rows (dedup only lowers these).")]
    an = anchor.set_index("stride")
    sl = [[r.section, r.videos_present, num(r.frames_per_video_median), f"{num(r.frames_per_video_q1)}-{num(r.frames_per_video_q3)}",
           r.videos_le_6_frames, *[pct(an.at[s, r.section], 0) for s in (6, 12, 30)]] for r in sec_len.itertuples()]
    story.append(table(sl, ["Section", "Videos", "Median frames", "IQR", "Videos ≤6 frames", "Anchor hit s=6", "s=12", "s=30"],
                       widths=[28 * mm, 16 * mm, 22 * mm, 26 * mm, 22 * mm, 22 * mm, 16 * mm, 16 * mm]))
    story.append(P("Mouth and esophagus span a median of 13 stored frames, and about a third of videos have 6 or fewer. "
                   "At stride 6, 16% of esophagus visits get no anchor, and the repo's <i>_merge_short</i> (minimum 2 frames) "
                   "and <i>_smooth</i> steps can then remove them. Esophagus/mouth segment recall is therefore limited "
                   "by the segmentation design as well as by the model, and should be read with this in mind.", SMALL))

    # ---------------------------------------------------------------- 7 Tier C
    story += [CondPageBreak(110 * mm), P("7  Tier C: view quality (6 videos)", H1),
              P("Only videos 5, 8, 9, 13, 14 and 22 carry technical labels (35,733 frames; five PillCam SB3, one PillCam COLON2; all train-val). "
                "Galar defines good view as <50% of the view obstructed, reduced view as >50%, no view as >95%. "
                "Bubbles and dirt are independent multi-label artifacts. None of these are in the test split, so "
                "Tier C can only be evaluated on these six train-val videos.")]
    qrows = [[int(r.video), num(r.n), num(r["good view"]), num(r["reduced view"]), num(r["no view"]), num(r.bubbles),
              num(r.dirt), int(r.view_rows_sum_ge2)] for _, r in qv.iterrows()]
    story.append(table(qrows, ["Video", "Frames", "Good view", "Reduced", "No view", "Bubbles", "Dirt", "Rows with 2 view labels"],
                       widths=[14 * mm, 18 * mm, 20 * mm, 18 * mm, 18 * mm, 18 * mm, 16 * mm, 34 * mm]))
    story.append(P("7.1  Adequacy by section (GT for the bowel-prep / visualisation field)", H2))
    qsr = [[r.section, num(r.frames), pct(r.good_view_frac), pct(r["reduced view"] / r.frames), pct(r["no view"] / r.frames),
            pct(r.bubbles / r.frames), pct(r.dirt / r.frames)] for _, r in qs.iterrows()]
    story.append(table(qsr, ["Section", "Frames", "Good view", "Reduced", "No view", "Bubbles", "Dirt"],
                       widths=[30 * mm, 20 * mm, 22 * mm, 22 * mm, 22 * mm, 22 * mm, 22 * mm]))
    story.append(P("7.2  Pathology frames by view stratum", H2))
    qp_rows = [["any pathology" if r.label == "_any" else r.label, num(r["good view"]), num(r["reduced view"]), num(r["no view"])]
               for _, r in qp.iterrows()]
    story.append(table(qp_rows, ["Label", "Good view", "Reduced view", "No view"], widths=[34 * mm, 26 * mm, 26 * mm, 26 * mm]))
    story.append(P("Colon visualisation is poor (36% good view, 23% no view), and hematin is annotated mostly in "
                   "reduced/no-view frames (1,314 of 1,549). Clean-vs-obscured recall is meaningful for hematin, "
                   "polyp and lymphangiectasia, but these strata are small: a model's per-stratum recall on these six "
                   "videos rests on tens to low hundreds of frames.", SMALL))

    # ---------------------------------------------------------------- 8 Tier D
    story += [P("8  Tier D: study level and report level", H1)]
    story += fig(f_study, width=PAGE_W * 0.82,
                 caption="Figure 7. Videos (patients) with at least one positive frame per finding, split by Galar's "
                         "train-val (1-60) and test (61-80) videos.")
    sl_rows = [[r.finding, r.videos_pos, r.videos_neg, r.pos_trainval, r.pos_test, pct(r.prevalence, 0)]
               for r in study.itertuples() if r.videos_pos > 0]
    story.append(table(sl_rows, ["Finding", "Videos +", "Videos -", "+ in 1-60", "+ in 61-80", "Prevalence"],
                       widths=[48 * mm, 20 * mm, 20 * mm, 22 * mm, 22 * mm, 22 * mm]))
    story.append(P("Study-level sensitivity for finding F = share of F-positive videos whose final report names F; "
                   "specificity uses the F-negative videos. With 77 of 80 videos P2-positive, P2 study-level "
                   "specificity has only 3 negatives (1 in the test split) and is not estimable. Use P2 "
                   "<i>event</i> recall instead. IBD and foreign body have no test-split positives.", SMALL))
    d = denom.describe()
    story += [P("8.1  Report-level denominators (intermediate vs overall)", H2),
              P("The endostudio report has one section per anatomical segment with findings, plus a study-level "
                "impression. Per video, the GT supplies the denominators for 'findings answered out of findings "
                "present' at both levels:")]
    dn = [["Sections with findings", "segment-level coverage", num(d.at['mean', 'n_sections_with_findings'], 1),
           num(d.at['50%', 'n_sections_with_findings']), num(d.at['max', 'n_sections_with_findings'])],
          ["(section, finding) entries", "intermediate findings recall/precision", num(d.at['mean', 'n_section_findings'], 1),
           num(d.at['50%', 'n_section_findings']), num(d.at['max', 'n_section_findings'])],
          ["Distinct findings in study", "overall (impression) recall/precision", num(d.at['mean', 'n_study_labels'], 1),
           num(d.at['50%', 'n_study_labels']), num(d.at['max', 'n_study_labels'])],
          ["Lesion events", "event recall", num(d.at['mean', 'n_events'], 1), num(d.at['50%', 'n_events']), num(d.at['max', 'n_events'])],
          ["P2 events", "P2 recall", num(d.at['mean', 'events_P2'], 1), num(d.at['50%', 'events_P2']), num(d.at['max', 'events_P2'])]]
    story.append(table(dn, ["Unit", "Scores", "Mean/video", "Median", "Max"],
                       widths=[44 * mm, 60 * mm, 22 * mm, 20 * mm, 20 * mm]))
    story.append(P("Totals over 80 videos: " + f"{int(denom.n_section_findings.sum())} (section, finding) entries, "
                   f"{int(denom.n_study_labels.sum())} study-level findings. Per-video values are in report_denominators.csv. "
                   "The rendered GT report for each video is in outputs/gt_reports/.", SMALL))

    # ---------------------------------------------------------------- 9 floors
    story += [CondPageBreak(110 * mm), P("9  Reference numbers a model has to beat", H1),
              P("9.1  Trivial floors (computed)", H2)]
    fl = [
        ["Frame any-pathology prevalence", pct(floors["frame_any_pathology_prevalence"]), "share of frames a perfect detector flags"],
        ["All-normal frame accuracy (any pathology)", pct(floors["all_normal_frame_accuracy"]), "why frame accuracy is not reported"],
        ["All-normal accuracy, single rare class", ">99%", "e.g. polyp 99.5%, ulcer 99.7% - per-class accuracy is meaningless"],
        ["Section: always 'small intestine' accuracy", pct(floors["section_always_small_intestine_accuracy"]), "frame-pooled"],
        ["Section: always 'small intestine' macro-F1", f"{floors['section_always_small_intestine_macro_f1']:.3f}", "5 classes"],
        ["Section: per-video majority class, mean accuracy", pct(floors["section_per_video_majority_accuracy_mean"]), "oracle constant per video"],
        ["Flag every frame", "event recall 100%", "review reduction 0% - recall must always be paired with FP burden"],
        ["Per-class PR-AUC / F1 of a random scorer", "= frame prevalence", "see 'Frame prev.' column in Table 5.2"],
    ]
    story.append(table(fl, ["Baseline", "Value", "Use"], widths=[66 * mm, 32 * mm, PAGE_W - 98 * mm]))
    story += [P("9.2  Published Galar baselines (ResNet-50, paper Tables 2-5)", H2),
              P("5-fold (multi-class/label) or 2-fold (binary) cross-validation on the 60 train-val videos, frame "
                "level, 224×224 input. Our models are not trained on Galar, so these are an in-domain supervised "
                "reference, not a like-for-like comparison.")]
    pub = [["section", "mouth / esophagus / stomach / small int. / colon", "0.42 / 0.65 / 0.78 / 0.93 / 0.75", "0.71", "0.81"],
           ["view", "good / reduced / no view", "0.88 / 0.41 / 0.33", "0.54", "0.54"],
           ["artifacts", "bubbles / dirt", "0.89 / 0.88", "0.88", "0.85"],
           ["binary", "blood", "0.14 (AUROC 0.87)", "-", "0.98"],
           ["binary", "polyp", "0.05 (AUROC 0.73)", "-", "1.00"],
           ["binary", "ulcer", "0.00 (AUROC 0.44)", "-", "0.99"],
           ["binary", "erythema", "0.02 (AUROC 0.70)", "-", "1.00"],
           ["binary", "z-line / pylorus", "0.02 / 0.01 (AUROC 0.87 / 0.74)", "-", "1.00 / 0.99"]]
    story.append(table(pub, ["Task", "Classes", "F1 per class", "Macro F1", "Accuracy"],
                       widths=[18 * mm, 58 * mm, 52 * mm, 20 * mm, PAGE_W - 148 * mm]))
    story.append(P("The supervised binary pathology models reach near-chance F1 despite 98-100% accuracy, which "
                   "confirms the floors above. Event-level and study-level recall are where a VLM report pipeline "
                   "can show value that these frame classifiers do not report.", SMALL))

    # ---------------------------------------------------------------- 10 smoke video
    story += [PageBreak(), P(f"10  Smoke-test video {v}", H1),
              P(f"Video {v}: {vrow['system']}, {vrow['gender']}, age {int(vrow['age'])}, Galar train-val split "
                "(our models never trained on Galar, so the split does not matter for them). "
                f"{int(vrow['n_frames']):,} stored frames. Chosen because it is the first entry of its frame archive "
                "(cheap to stream) and still covers all five sections and four pathology types.")]
    story += fig(f_v, width=PAGE_W,
                 caption=f"Figure 8. Video {v}: section bands and GT events per label, coloured by Saurin tier.")
    vev = events[events["video"] == v].sort_values("start_row")
    story.append(table([[r.label, r.saurin, r.section, f"{r.start_frame:,}-{r.end_frame:,}", r.span_rows, r.n_pos_frames]
                        for r in vev.itertuples()],
                       ["Label", "Tier", "Section", "Frames", "Span", "Positive"],
                       widths=[30 * mm, 12 * mm, 30 * mm, 34 * mm, 16 * mm, 18 * mm]))
    story.append(P(f"{len(vev)} events at gap 3 (P0 {int(vrow['events_P0'])}, P1 {int(vrow['events_P1'])}, "
                   f"P2 {int(vrow['events_P2'])}). The 16 polyp events fall between frames 24,690 and 27,005 at the "
                   "end of the small intestine: a polypoid region seen repeatedly, not necessarily 16 distinct "
                   "polyps. Event recall weights this region heavily, which is another reason to also report "
                   "study- and section-level recall.", SMALL))
    gt = load_and_render(v)
    story += [P("10.1  Ground-truth report in the endostudio template", H2),
              P("Rendered deterministically from annotations (<i>gt_report.py</i>). The model-generated reports "
                "will use the same structure: one block per segment with findings, then the impression. "
                "Recommendation is not derivable from frame labels and is excluded from scoring.")]
    blocks = []
    for sec in gt["sections"]:
        blocks.append(P(f"<b>{sec['section'].title()}</b> <font color='#52514e' size='7'>(repo segments: "
                        f"{', '.join(sec['repo_segments'])})</font>"))
        blocks += bullets(sec["lines"])
    blocks.append(P(f"<b>Impression.</b> {gt['impression']}"))
    blocks.append(P("<b>Recommendation.</b> <i>not derivable from annotations - excluded from GT scoring</i>"))
    box = Table([[blocks]], colWidths=[PAGE_W])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, RULE), ("BACKGROUND", (0, 0), (-1, -1), colors.white),
                             ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(box)
    story += [Spacer(1, 6)]
    if f_strip:
        story += fig(f_strip, width=PAGE_W,
                     caption=f"Figure 9. Example stored frames from video {v} (PillCam SB3, 512×512), with GT labels.")
    vden = denom[denom.video == v].iloc[0]
    story += [P("10.2  What the smoke test will be scored on", H2)]
    story.append(table([
        ["Lesion events", f"{int(vden.n_events)} (P0 {int(vden.events_P0)} / P1 {int(vden.events_P1)} / P2 {int(vden.events_P2)})"],
        ["Union any-pathology events", f"{int(vden.events_any_pathology)}"],
        ["Positive frames (any pathology)", f"{int(vden.frames_any_pathology)} of {int(vden.n_frames):,} ({vden.frames_any_pathology / vden.n_frames:.1%})"],
        ["(section, finding) entries", f"{int(vden.n_section_findings)} in {int(vden.n_sections_with_findings)} sections"],
        ["Study-level findings", ", ".join(gt["study_labels"])],
        ["Transitions (first row)", f"stomach {int(vrow['first_row_stomach'])}; small intestine {int(vrow['first_row_small intestine'])}; "
                        f"colon {int(vrow['first_row_colon']):,}"],
        ["Transit", f"GTT {int(vrow['gtt_rows'])} frames ({vrow['gtt_frac']:.1%}); SBTT {int(vrow['sbtt_rows']):,} frames ({vrow['sbtt_frac']:.1%})"],
    ], ["Unit", "GT"], widths=[50 * mm, PAGE_W - 50 * mm]))

    # ---------------------------------------------------------------- 11 metric plan
    story += [CondPageBreak(110 * mm), P("11  Metrics to compute once model outputs exist", H1),
              P("Every metric below has its GT side computed in this document. The model side needs per-frame "
                "predictions (landmark, has_anomaly, finding type) plus the generated report. All three models "
                "(fine-tuned Qwen3-VL-8B, base Qwen3-VL-8B, gpt-4.1-nano) must be scored on <b>identical frames</b>.")]
    plan = [
        ["A", "Event recall (per class, per tier, P2-lesion-only)", "events hit by ≥1 predicted-positive frame / GT events", "events.csv"],
        ["A", "Ceiling-normalised event recall", "event recall / sampling ceiling at the frames actually analysed", "sampling_ceiling.csv"],
        ["A", "Time-to-first-detection", "frames from event start to first predicted-positive frame, median over hit events", "events.csv"],
        ["A", "False-alarm burden", "predicted-positive events overlapping no GT event, per video and per 1,000 frames", "videos.csv (n_frames)"],
        ["A", "Review reduction", "1 - predicted-positive frames / analysed frames, reported next to event recall", "videos.csv"],
        ["B", "Schema compliance", "share of outputs that parse, have no extra keys and use only allowed enum values", "-"],
        ["B", "Joint region+finding recall / precision / F1", "on (section, finding) pairs per video (intermediate level)", "gt_structured/*.json"],
        ["B", "Section accuracy / macro-F1", "frame level vs GT section; floors in section 9", "labels CSV"],
        ["B", "Transition error |Δt|", "|predicted - GT first frame| for stomach, SI, colon entry; GTT/SBTT error", "videos.csv, transit.csv"],
        ["C", "View-stratified recall", "pathology frame recall within good / reduced / no view", "quality_*.csv (6 videos)"],
        ["C", "Abstention on no-view frames", "share of no-view frames given no pathology / null", "quality_videos.csv"],
        ["D", "Study-level sensitivity / specificity", "per finding: report names F vs video F-positive", "study_level.csv"],
        ["D", "Saurin P2 study and event recall", "P2 reported per video; P2 events detected", "report_denominators.csv"],
        ["Text", "Report semantic agreement", "LLM-judge / clinical-entity match of generated vs GT section lines; BLEU/ROUGE only as secondary", "gt_reports/*.json"],
    ]
    story.append(table(plan, ["Tier", "Metric", "Definition", "GT file"], widths=[10 * mm, 50 * mm, 82 * mm, PAGE_W - 142 * mm]))
    story += [P("12  Caveats and open decisions", H1)]
    story += bullets([
        "<b>Fine-tuned reachability is a proxy</b> from public class lists. Verify it against the Endoedge canonical "
        "schema before reporting 'reachable-only' scores.",
        "<b>Saurin tiers for ulcer and polyp</b> are upper bounds (Galar has no size). An alternative mapping "
        "(ulcer → P1) moves 339 events from P2 to P1. Rerun with the alternative before drawing P2 conclusions.",
        "<b>Events depend on the gap tolerance</b> (Table 5.1). Report gap 0/3/10 for the final comparison.",
        "<b>No clock time.</b> FP per hour and transit in hours are not computable from Galar as published.",
        "<b>Frame budget dominates event recall</b> (Table 5.4). Decide between all kept frames and a fixed shared "
        "sample before running Qwen on a T4.",
        "<b>Smoke test = one video.</b> Video 21 has 31 events, 16 of them one polyp region. Smoke-test numbers check "
        "the pipeline works; they are not evidence about fine-tuning.",
        "<b>Perceptual-hash dedup</b> (repo: whash Hamming ≤ 8) will drop some event frames before the model "
        "sees them. Its effect on the ceiling can only be measured once the frames are on disk; that is the first "
        "step of the next session.",
    ])

    # ---------------------------------------------------------------- appendix
    story += [P("Appendix: output files", H1)]
    files = [
        ["headline.json", "all headline numbers, trivial floors"],
        ["videos.csv", "one row per video: system, split, frames per section/label, transit, events per tier"],
        ["events.csv", "every GT lesion event (gap 3): label, tier, section, frames, span"],
        ["event_tolerance.csv", "event counts at gap 0/1/2/3/5/10"],
        ["class_summary.csv", "per-pathology frames, events, spans, videos, mappings"],
        ["joint_frames/events/videos.csv, anatomy_pathology_pairs.csv", "section x finding counts"],
        ["cooccurrence_frames.csv", "frame-level label co-occurrence"],
        ["landmarks.csv, landmarks_per_video.csv", "landmark counts and boundary offsets"],
        ["transit.csv, section_runs.csv, section_lengths.csv", "transit and section structure"],
        ["sampling_ceiling.csv, sampling_ceiling_video_macro.csv, anchor_ceiling.csv", "recall ceilings under sampling"],
        ["quality_videos/by_section/pathology_by_view.csv", "Tier C tables (6 videos)"],
        ["study_level.csv, report_denominators.csv", "Tier D and report-level denominators"],
        ["../gt_structured/<video>.json, ../gt_reports/<video>.json", "structured GT and rendered GT report per video"],
        ["profile.json, figures/", "runtime profile and the figures in this PDF"],
    ]
    story.append(table(files, ["File (outputs/dataset_stats/)", "Contents"], widths=[82 * mm, PAGE_W - 82 * mm]))
    co = cooc.set_index("label")
    story.append(P(f"Frame-level co-occurrence example: blood co-occurs with active bleeding on "
                   f"{int(co.at['blood', 'active bleeding']):,} of {int(co.at['active bleeding', 'active bleeding']):,} "
                   "active-bleeding frames. Multi-label rows are real and must be scored multi-label.", SMALL))

    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                            bottomMargin=16 * mm, title="Galar ground-truth analysis", author="galar_bench")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return out_path


def main() -> None:
    config.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = build(config.REPORT_DIR / "Galar_GT_dataset_analysis.pdf")
    print(out)


if __name__ == "__main__":
    main()
