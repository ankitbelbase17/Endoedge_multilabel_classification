"""Benchmark PDF: one or more pipeline runs vs Galar GT, report-relevant metrics only.

    python -m galar_bench.reports.eval_pdf --runs A=<run_dir_name> B=<run_dir_name> \
        --notes outputs/benchmarks/smoke_v21_notes.json --out reports/GPT_smoke_v21_benchmark.pdf

Numbers come from <run>/eval/metrics.json; interpretation paragraphs come from
the notes JSON (written after reading the numbers), keys: summary, findings
(list), caveats (list), next (list).
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import CondPageBreak, PageBreak, SimpleDocTemplate, Spacer, Table, TableStyle

from galar_bench import config
from galar_bench.data.galar_labels import load_video
from galar_bench.eval import lexicon
from galar_bench.groundtruth.gt_report import load_and_render
from galar_bench.pipeline.stages import DEVIATIONS
from galar_bench.reports import figures_eval as FE
from galar_bench.reports.dataset_pdf import (
    CALLOUT, H1, H2, PAGE_W, RULE, SMALL, SUB, TITLE, P, bullets, fig, table,
)


def f(x, d=2):
    return "-" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def _sbtt(x):
    """Negative predicted small-bowel transit = model put colon before small bowel; not a duration."""
    return "invalid" if isinstance(x, (int, float)) and x < 0 else f(x)


def pc(x, d=0):
    return "-" if x is None else f"{100 * x:.{d}f}%"


def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 7)
    canvas.setFillColor(colors.HexColor("#52514e"))
    canvas.drawString(15 * mm, 10 * mm, "Galar report benchmark — GPT smoke test")
    canvas.drawRightString(A4[0] - 15 * mm, 10 * mm, f"page {doc.page}")
    canvas.restoreState()


def report_box(sections_lines: list[tuple[str, list[str]]], impression: str, recommendation: str | None):
    blocks = []
    for title, lines in sections_lines:
        blocks.append(P(f"<b>{title}</b>"))
        blocks += bullets(lines, SMALL)
    if not sections_lines:
        blocks.append(P("No mucosal abnormality was identified.", SMALL))
    blocks.append(P(f"<b>Impression.</b> {impression}", SMALL))
    if recommendation is not None:
        blocks.append(P(f"<b>Recommendation.</b> {recommendation or '<i>(not derivable from annotations)</i>'}", SMALL))
    box = Table([[blocks]], colWidths=[PAGE_W])
    box.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 0.6, RULE), ("LEFTPADDING", (0, 0), (-1, -1), 7),
                             ("RIGHTPADDING", (0, 0), (-1, -1), 7), ("TOPPADDING", (0, 0), (-1, -1), 5),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    return box


def build(runs: dict[str, Path], notes: dict, out: Path) -> Path:
    M = {k: json.loads((d / "eval" / "metrics.json").read_text()) for k, d in runs.items()}
    states = {k: json.loads((d / "run_state.json").read_text()) for k, d in runs.items()}
    reports = {k: json.loads((d / "report.json").read_text()) for k, d in runs.items()}
    first = next(iter(M.values()))
    video = first["video"]
    labels = list(runs)
    max_rows = next(iter(states.values()))["config"].get("max_rows")
    gt = load_and_render(video, max_rows)
    df = load_video(video)
    if max_rows:  # partial-video run: GT restricted to the frames the model saw
        df = df[df["row"] < max_rows].reset_index(drop=True)

    story = [P(f"GPT report benchmark on Galar video {video}", TITLE),
             P(f"Smoke test of the endostudio pipeline mirror with {first['model']}, scored against "
               f"Galar-derived ground truth on the metrics that feed the final endoscopy report. "
               + (f"Partial video: first {max_rows:,} of {len(load_video(video)):,} stored frames; ground truth "
                  f"restricted to the same frames. " if max_rows else "")
               + f"Generated {date.today():%d %b %Y}.", SUB)]
    story.append(P(notes.get("summary", ""), CALLOUT))

    # ── headline table ──────────────────────────────────────────────────────
    def row(name, getter, fmt=pc):
        return [name, *[fmt(getter(M[k])) for k in labels]]
    head = [
        row("Frames kept after preprocessing", lambda m: m["n_kept"] / m["n_frames"]),
        row("R1  Frame-level section accuracy", lambda m: m["R1_anatomy"]["frame_section_accuracy"]),
        row("R1  Sections visited: recall", lambda m: m["R1_anatomy"]["sections_visited"]["recall"]),
        row("R1  Colon-entry error (frames)", lambda m: m["R1_anatomy"]["transitions"]["colon"]["abs_err_rows"], f),
        row("R1  Small-bowel-entry error (frames)", lambda m: m["R1_anatomy"]["transitions"]["small intestine"]["abs_err_rows"], f),
        row("R2  Study findings: recall", lambda m: m["R2_findings"]["study_level_text"]["recall"]),
        row("R2  Study findings: precision", lambda m: m["R2_findings"]["study_level_text"]["precision"]),
        row("R2  (Section, finding): F1", lambda m: m["R2_findings"]["section_level_text"]["f1"]),
        row("R2  P2 findings named (study)", lambda m: m["R2_findings"]["p2_study_recall"]),
        row("R3  Impression: finding recall", lambda m: m["R3_impression"]["recall"]),
        row("R4  Event recall: flagged, right type", lambda m: m["R4_evidence"]["event_recall"]["all"]["flagged_type"]),
        row("R4  Event recall: cited in report", lambda m: m["R4_evidence"]["event_recall"]["all"]["cited"]),
        row("R4  P2 event recall: cited", lambda m: m["R4_evidence"]["event_recall"]["P2"]["cited"]),
        row("R4  Citation precision (any pathology)", lambda m: m["R4_evidence"]["citation_precision_any"]),
        row("R4  False-alarm frames / 1,000 kept", lambda m: m["R4_evidence"]["false_alarm_frames_per_1000_kept"], lambda x: f(x, 0)),
        row("R5  Cost (USD)", lambda m: m["R5_cost"]["cost_usd"], lambda x: "-" if x is None else f"${x:.2f}"),
    ]
    story.append(table(head, ["Metric", *labels], widths=[78 * mm] + [(PAGE_W - 78 * mm) / len(labels)] * len(labels)))
    story.append(P("Variant definitions: " + "; ".join(
        f"<b>{k}</b> = blur gate '{states[k]['config']['blur']}' "
        f"(threshold {states[k]['stage_info']['preprocess']['blur_threshold']:.1f})" for k in labels)
        + ". Everything else is identical.", SMALL))

    # ── what was run ─────────────────────────────────────────────────────────
    story += [P("1  What was run", H1),
              P("The endostudio celery_worker stages, reproduced without Mongo/S3/Celery. Repo logic and prompt "
                "text are copied verbatim (<i>galar_bench/pipeline/</i>). Order: extract (JPEG q85, blur score, "
                "wavelet hash) -> preprocess (blur gate, whash Hamming ≤ 8 dedup against the last kept frame) -> "
                "segment (landmark asked on every 6th kept frame, smoothed, propagated, short runs merged) -> analyse "
                "(one call per kept frame: has_anomaly, finding_type, label, description, confidence) -> report "
                "(per landmark, first 15 flagged frames become numbered observations, the model writes 1-3 cited "
                "sentences) -> summary (impression + recommendation). "
                + notes.get("backend_note", "Segmentation and frame analysis went through the OpenAI Batch API.")),
              P("Deviations from the repo", H2)]
    story += bullets(DEVIATIONS, SMALL)
    pre_rows = []
    for k in labels:
        si = states[k]["stage_info"]
        pre_rows.append([k, si["preprocess"]["sampled"], si["preprocess"]["blurry"], si["preprocess"]["redundant"],
                         si["preprocess"]["kept"], si["segment"]["anchors"], si["analyse"]["analysed"],
                         si["analyse"]["failed"], M[k]["R4_evidence"]["flagged_frames"],
                         M[k]["R4_evidence"]["observations_passed_to_writer"], M[k]["R4_evidence"]["cited_frames"]])
    story.append(Spacer(1, 4))
    story.append(table(pre_rows, ["Run", "Frames", "Blurry", "Redundant", "Kept", "Anchors", "Analysed", "Failed",
                                  "Flagged", "To writer", "Cited"], widths=[12 * mm] + [16 * mm] * 10))

    # ── R4 funnel first: it explains everything else ────────────────────────
    story += [CondPageBreak(90 * mm), P("2  Evidence chain: where lesion events are lost (R4)", H1),
              P("A GT lesion event (section 5 of the dataset report) is followed through the pipeline: is one of "
                "its frames kept, flagged abnormal (with the right finding type), passed to the report writer "
                "(max 15 flagged frames per landmark), and finally cited by a report sentence? 'Kept or "
                "represented' also credits an event whose frames were de-duplicated onto a kept frame.")]
    story += fig(FE.funnel(M, f"eval_funnel_v{video}"), width=PAGE_W * 0.95,
                 caption="Figure 1. Share of GT lesion events surviving each pipeline step, per variant.")
    steps = ["kept", "kept_or_represented", "flagged_any", "flagged_type", "observed", "cited"]
    tier_rows = []
    for grp in ["all", "P0", "P1", "P2", "P2_lesion_only"] + sorted(
            g for g in first["R4_evidence"]["event_recall"] if g.startswith("label:")):
        for k in labels:
            r = M[k]["R4_evidence"]["event_recall"].get(grp)
            if r and r["n_events"]:
                tier_rows.append([grp.replace("label:", ""), k, r["n_events"], *[pc(r[s]) for s in steps]])
    story.append(table(tier_rows, ["Group", "Run", "GT events", "Kept", "Kept/rep.", "Flagged", "Flagged type",
                                   "To writer", "Cited"],
                       widths=[30 * mm, 10 * mm, 16 * mm] + [(PAGE_W - 56 * mm) / 6] * 6))
    ev_rows = []
    for k in labels:
        e = M[k]["R4_evidence"]
        ev_rows.append([k, e["flagged_frames"], pc(e["flag_precision_any"]), pc(e["flag_precision_type"]),
                        pc(e["flag_recall_frames"]), e["false_alarm_frames"], e["false_alarm_events"],
                        pc(e["review_reduction_vs_all"], 1), e["flagged_dropped_by_max_observations"],
                        pc(e["citation_precision_any"]), pc(e["citation_precision_type"])])
    story.append(Spacer(1, 4))
    story.append(table(ev_rows, ["Run", "Flagged frames", "Flag prec. (any)", "Flag prec. (type)", "Flag recall (kept pos.)",
                                 "False-alarm frames", "False-alarm episodes", "Review reduction", "Flagged not passed (cap 15)",
                                 "Citation prec. (any)", "Citation prec. (type)"],
                       widths=[10 * mm] + [(PAGE_W - 10 * mm) / 10] * 10))

    # ── R1 anatomy ───────────────────────────────────────────────────────────
    story += [CondPageBreak(90 * mm), P("3  Anatomy section of the report (R1)", H1)]
    story += fig(FE.section_tracks(video, df["section"].to_numpy(), runs, f"eval_tracks_v{video}"), width=PAGE_W,
                 caption="Figure 2. Ground-truth sections vs the landmark each kept frame was assigned "
                         "(repo landmarks mapped to Galar sections).")
    an_rows = []
    for k in labels:
        a = M[k]["R1_anatomy"]
        t = a["transitions"]
        an_rows.append([k, pc(a["frame_section_accuracy"]), f(a["section_macro_f1_gt_sections"]),
                        ", ".join(a["sections_visited"]["pred"]), str(a["segment_runs_pred"]),
                        *[f(t[s]["abs_err_rows"]) for s in ("stomach", "small intestine", "colon")],
                        f"{f(a['gtt_rows']['pred'])} / {f(a['gtt_rows']['gt'])}",
                        f"{_sbtt(a['sbtt_rows']['pred'])} / {f(a['sbtt_rows']['gt'])}",
                        f"{a['completeness_reached_colon']['pred']} / {a['completeness_reached_colon']['gt']}"])
    story.append(table(an_rows, ["Run", "Section acc.", "Macro-F1", "Sections in report", "Segments",
                                 "|Δ| stomach", "|Δ| SI", "|Δ| colon", "GTT pred/GT", "SBTT pred/GT", "Reached colon pred/GT"],
                       widths=[10 * mm, 15 * mm, 14 * mm, 40 * mm, 14 * mm, 14 * mm, 13 * mm, 14 * mm, 17 * mm, 19 * mm, 20 * mm]))
    ps_rows = []
    for k in labels:
        for sec, v in M[k]["R1_anatomy"]["per_section"].items():
            ps_rows.append([k, sec, v["gt_kept_frames"], pc(v["recall"]), pc(v["precision"]), f(v["f1"])])
    story.append(Spacer(1, 4))
    story.append(table(ps_rows, ["Run", "Section", "GT kept frames", "Recall", "Precision", "F1"],
                       widths=[12 * mm, 34 * mm, 26 * mm, 22 * mm, 22 * mm, 18 * mm]))

    # ── R2/R3 findings ───────────────────────────────────────────────────────
    story += [CondPageBreak(80 * mm), P("4  Findings and impression (R2, R3)", H1),
              P("Report sentences are mapped to Galar reporting categories with a fixed lexicon and a negation "
                "rule (<i>eval/lexicon.py</i>; blood, active bleeding and hematin are scored as one 'bleeding "
                "sign' category). Study level = union over all sentences; section level = (section, category) "
                "pairs, the section being the report heading's landmark.")]
    cats = sorted(set(first["R2_findings"]["gt_study_categories"]) |
                  {c for k in labels for c in M[k]["R2_findings"]["per_category"]})
    cat_rows = []
    for c in cats:
        gt_has = c in first["R2_findings"]["gt_study_categories"]
        cat_rows.append([c, lexicon.CATEGORY_TIER.get(c, "-"), "present" if gt_has else "-",
                         *[("named" if M[k]["R2_findings"]["per_category"].get(c, {}).get("reported") else "-")
                           + (" (impression)" if c in M[k]["R3_impression"]["categories"] else "") for k in labels]])
    story.append(table(cat_rows, ["Category", "Tier", "GT", *[f"Report {k}" for k in labels]],
                       widths=[34 * mm, 12 * mm, 20 * mm] + [(PAGE_W - 66 * mm) / len(labels)] * len(labels)))
    sc_rows = []
    for k in labels:
        r2 = M[k]["R2_findings"]
        for lvl in ("study_level_text", "section_level_text", "section_level_structured_citations"):
            s = r2[lvl]
            sc_rows.append([k, lvl.replace("_", " "), s["tp"], s["fp"], s["fn"], pc(s["precision"]), pc(s["recall"]),
                            f(s["f1"]), "; ".join(s["missed"])[:90], "; ".join(s["hallucinated"])[:90]])
        r3 = M[k]["R3_impression"]
        sc_rows.append([k, "impression", r3["tp"], r3["fp"], r3["fn"], pc(r3["precision"]), pc(r3["recall"]), f(r3["f1"]),
                        "; ".join(r3["missed"]), "; ".join(r3["hallucinated"])])
    story.append(Spacer(1, 4))
    story.append(table(sc_rows, ["Run", "Level", "TP", "FP", "FN", "Prec.", "Recall", "F1", "Missed", "Not in GT"],
                       widths=[9 * mm, 30 * mm, 8 * mm, 8 * mm, 8 * mm, 13 * mm, 13 * mm, 11 * mm, 40 * mm, 40 * mm]))

    # ── reports side by side ─────────────────────────────────────────────────
    story += [PageBreak(), P("5  The reports", H1), P("Ground truth (from annotations)", H2)]
    story.append(report_box([(f"{s['section'].title()}", s["lines"]) for s in gt["sections"]], gt["impression"],
                            gt["recommendation"]))
    for k in labels:
        r = reports[k]
        story.append(CondPageBreak(110 * mm))  # keep heading with its report box
        story.append(P(f"Generated, variant {k}", H2))
        story.append(report_box([(s["landmark"].replace("_", " ").title(), [ln["text"] for ln in s["lines"]])
                                 for s in r["sections"]], r["impression"], r["recommendation"]))
        strip = FE.cited_strip(runs[k], f"eval_cited_{k}_v{video}")
        n_tiles = min(8, len(json.loads((runs[k] / "intermediary" / "manifest.json").read_text())))
        story += fig(strip, width=PAGE_W * max(0.35, n_tiles / 8), caption=f"Cited frames (variant {k}), Galar frame number and the model's "
                                                  "finding_type. Full set in intermediary/.")

    # ── cost ─────────────────────────────────────────────────────────────────
    story += [CondPageBreak(60 * mm), P("6  Cost, validity and time (R5)", H1)]
    c_rows = []
    for k in labels:
        c = M[k]["R5_cost"]
        c_rows.append([k, c["calls"], ", ".join(f"{s} {v:.1%}" for s, v in c["schema_valid_rate"].items()),
                       f"{c['prompt_tokens']:,} / {c['completion_tokens']:,}", f"${c['cost_usd']:.3f}",
                       ", ".join(f"{s} {v:.0f}s" for s, v in c["stage_wall_s"].items())])
    story.append(table(c_rows, ["Run", "Calls", "Schema-valid rate per stage", "Tokens in / out", "Cost", "Stage wall time"],
                       widths=[10 * mm, 14 * mm, 50 * mm, 30 * mm, 16 * mm, PAGE_W - 120 * mm]))

    story += [P("7  What this shows", H1)]
    story += bullets(notes.get("findings", []))
    story += [P("Caveats", H2)]
    story += bullets(notes.get("caveats", []), SMALL)
    story += [P("Next", H2)]
    story += bullets(notes.get("next", []), SMALL)

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=15 * mm, rightMargin=15 * mm, topMargin=14 * mm,
                            bottomMargin=16 * mm, title=f"GPT report benchmark, Galar video {video}")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="LABEL=run_name")
    ap.add_argument("--notes", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = {s.split("=", 1)[0]: config.OUTPUT_DIR / "runs" / s.split("=", 1)[1] for s in a.runs}
    notes = json.loads(a.notes.read_text(encoding="utf-8")) if a.notes else {}
    print(build(runs, notes, a.out))


if __name__ == "__main__":
    main()
