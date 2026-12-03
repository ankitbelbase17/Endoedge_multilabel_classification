"""Score one pipeline run against Galar ground truth — report-relevant metrics only.

    python -m galar_bench.eval.report_metrics --run v21_gpt-4.1-mini_galar

Writes <run>/eval/metrics.json plus CSV tables. Groups (all feed a field of the
final report):
  R1 anatomy     - segments listed in the report: sections visited, frame-level
                   section accuracy, transition frames, transit, completeness
  R2 findings    - what the report text says: study-level and (section, finding)
                   recall / precision / F1, P2 recall, hallucinated findings
  R3 impression  - findings named in the impression vs the study's GT findings
  R4 evidence    - frames behind the report: event recall at each pipeline step
                   (kept -> flagged -> passed to the writer -> cited), citation
                   precision, false-alarm burden, review reduction
  R5 cost        - schema validity, calls, tokens, USD, wall time
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from galar_bench import config, taxonomy
from galar_bench.data.galar_labels import load_video
from galar_bench.eval import lexicon
from galar_bench.groundtruth.events import extract_events, positive_runs
from galar_bench.logging_utils import setup_logging
from galar_bench.pipeline.prompts import GALAR_VOCAB_TO_LABEL

log = logging.getLogger("eval")

LANDMARK_TO_SECTION = {seg: sec for sec, segs in taxonomy.REPO_SEGMENTS.items() for seg in segs}
LANDMARK_TO_SECTION.update({"ge_junction": "esophagus", "pylorus": "stomach"})
TRANSITIONS = ["stomach", "small intestine", "colon"]


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else (0.0 if (p is not None and r is not None) else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f}


def _fmt(item) -> str:
    return f"{item[0]}: {item[1]}" if isinstance(item, tuple) else str(item)


def frame_category(f: dict) -> str | None:
    lbl = GALAR_VOCAB_TO_LABEL.get(f.get("finding_type") or "", None)
    return lexicon.CATEGORY.get(lbl) if lbl else None


def evaluate(run_dir) -> dict:
    run = json.loads((run_dir / "run_state.json").read_text())
    video = run["config"]["video"]
    frames = json.loads((run_dir / "frames.json").read_text())
    segments = json.loads((run_dir / "segments.json").read_text())
    report = json.loads((run_dir / "report.json").read_text())
    df = load_video(video)
    if run["config"].get("max_rows"):  # dev subset runs
        df = df[df["row"] < run["config"]["max_rows"]].copy()
    n_total = len(df)
    gt_section = df["section"].to_numpy()
    any_path = df[taxonomy.PATHOLOGIES].to_numpy().max(axis=1)
    row_labels = {r: {lbl for lbl in taxonomy.PATHOLOGIES if df.at[r, lbl] == 1} for r in np.flatnonzero(any_path)}

    kept = [f for f in frames if not f["is_blurry"] and not f["is_redundant"]]
    by_order = {f["order"]: f for f in frames}
    out: dict = {"video": video, "model": run["config"]["model"], "vocab": run["config"]["vocab"],
                 "blur": run["config"].get("blur", "repo"),
                 "n_frames": n_total, "n_kept": len(kept),
                 "preprocess": run["stage_info"]["preprocess"]}

    # ── R1 anatomy ────────────────────────────────────────────────────────────
    pred_sec = {f["row"]: LANDMARK_TO_SECTION[f["landmark"]] for f in kept if f.get("landmark")}
    rows = np.array(sorted(pred_sec))
    y_true = gt_section[rows]
    y_pred = np.array([pred_sec[r] for r in rows])
    per_sec = {}
    for sec in taxonomy.SECTIONS:
        if (y_true == sec).any() or (y_pred == sec).any():
            tp = int(((y_true == sec) & (y_pred == sec)).sum())
            per_sec[sec] = prf(tp, int(((y_true != sec) & (y_pred == sec)).sum()),
                               int(((y_true == sec) & (y_pred != sec)).sum()))
            per_sec[sec]["gt_kept_frames"] = int((y_true == sec).sum())
    gt_present = [s for s in taxonomy.SECTIONS if (gt_section == s).any()]
    f1s = [per_sec[s]["f1"] or 0.0 for s in gt_present if s in per_sec]
    seg_sections = [LANDMARK_TO_SECTION[s["landmark"]] for s in segments]
    visited_pred, visited_gt = set(seg_sections), set(gt_present)
    first_gt = {s: int(np.flatnonzero(gt_section == s)[0]) for s in gt_present}
    first_pred = {}
    for s in segments:
        first_pred.setdefault(LANDMARK_TO_SECTION[s["landmark"]], s["start_row"])
    trans = {}
    for s in TRANSITIONS:
        g, p = first_gt.get(s), first_pred.get(s)
        trans[s] = {"gt_row": g, "pred_row": p,
                    "abs_err_rows": abs(p - g) if g is not None and p is not None else None,
                    "abs_err_frac": abs(p - g) / n_total if g is not None and p is not None else None}

    def transit(a, b, src):
        return src[b] - src[a] if a in src and b in src else None
    out["R1_anatomy"] = {
        "frame_section_accuracy": float((y_true == y_pred).mean()),
        "section_macro_f1_gt_sections": float(np.mean(f1s)) if f1s else None,
        "per_section": per_sec,
        "sections_visited": {"gt": sorted(visited_gt, key=taxonomy.SECTIONS.index),
                             "pred": sorted(visited_pred, key=taxonomy.SECTIONS.index),
                             **prf(len(visited_gt & visited_pred), len(visited_pred - visited_gt),
                                   len(visited_gt - visited_pred))},
        "segment_runs_pred": len(segments),
        "segment_sequence_pred": seg_sections,
        "transitions": trans,
        "gtt_rows": {"gt": transit("stomach", "small intestine", first_gt),
                     "pred": transit("stomach", "small intestine", first_pred)},
        "sbtt_rows": {"gt": transit("small intestine", "colon", first_gt),
                      "pred": transit("small intestine", "colon", first_pred)},
        "completeness_reached_colon": {"gt": "colon" in visited_gt, "pred": "colon" in visited_pred},
        "landmark_counts_pred": pd.Series([f["landmark"] for f in kept]).value_counts().to_dict(),
    }

    # ── GT events and categories ────────────────────────────────────────────
    events = []
    for lbl in taxonomy.PATHOLOGIES:
        events += extract_events(df, lbl, config.DEFAULT_GAP)
    gt_pairs = {(e.section, lexicon.CATEGORY[e.label]) for e in events}
    gt_study = {lexicon.CATEGORY[e.label] for e in events}

    # ── R2 findings in report text ───────────────────────────────────────────
    line_rows, pred_pairs, struct_pairs = [], set(), set()
    for s in report["sections"]:
        sec = LANDMARK_TO_SECTION[s["landmark"]]
        for ln in s["lines"]:
            hits = lexicon.extract(ln["text"])
            cats = {h["category"] for h in hits if not h["negated"]}
            pred_pairs |= {(sec, c) for c in cats}
            for o in ln["cited_orders"]:
                c = frame_category(by_order[o])
                if c:
                    struct_pairs.add((sec, c))
            line_rows.append({"landmark": s["landmark"], "section": sec, "text": ln["text"],
                              "categories": sorted(cats),
                              "negated": sorted({h["category"] for h in hits if h["negated"]}),
                              "cited_frames": [by_order[o]["galar_frame"] for o in ln["cited_orders"]]})
    pred_study = {c for _, c in pred_pairs}

    def set_scores(pred: set, gt: set) -> dict:
        return {**prf(len(pred & gt), len(pred - gt), len(gt - pred)),
                "missed": sorted(map(_fmt, gt - pred)), "hallucinated": sorted(map(_fmt, pred - gt))}
    p2_gt = {c for c in gt_study if lexicon.CATEGORY_TIER[c] == "P2"}
    out["R2_findings"] = {
        "gt_study_categories": sorted(gt_study),
        "study_level_text": set_scores(pred_study, gt_study),
        "section_level_text": set_scores(pred_pairs, gt_pairs),
        "section_level_structured_citations": set_scores(struct_pairs, gt_pairs),
        "p2_study_recall": (len(pred_study & p2_gt) / len(p2_gt)) if p2_gt else None,
        "per_category": {c: {"gt": c in gt_study, "reported": c in pred_study,
                             "tier": lexicon.CATEGORY_TIER[c]} for c in sorted(gt_study | pred_study)},
        "lines": line_rows,
    }

    # ── R3 impression ────────────────────────────────────────────────────────
    imp_cats = lexicon.categories(report["impression"])
    out["R3_impression"] = {"categories": sorted(imp_cats), **set_scores(imp_cats, gt_study),
                            "p2_recall": (len(imp_cats & p2_gt) / len(p2_gt)) if p2_gt else None,
                            "text": report["impression"], "recommendation": report["recommendation"]}

    # ── R4 evidence chain ────────────────────────────────────────────────────
    order_of_row = {f["row"]: f["order"] for f in frames}
    rep_of = {}
    for f in frames:  # representative kept frame of every row (itself, its dedup keeper, or None if blurry)
        rep_of[f["row"]] = f["order"] if not (f["is_blurry"] or f["is_redundant"]) else f.get("redundant_of")
    flagged = {f["order"] for f in kept if f.get("has_anomaly")}
    observed = {o for s in report["sections"] for o in s["observation_orders"]}
    cited = {o for s in report["sections"] for ln in s["lines"] for o in ln["cited_orders"]}
    kept_orders = {f["order"] for f in kept}

    ev_rows = []
    for e in events:
        cat = lexicon.CATEGORY[e.label]
        own = {order_of_row[r] for r in e.rows}
        reps = {rep_of[r] for r in e.rows if rep_of.get(r) is not None}
        typed = {o for o in own & flagged if frame_category(by_order[o]) == cat}
        ev_rows.append({
            "label": e.label, "category": cat, "tier": e.saurin, "section": e.section,
            "start_frame": e.start_frame, "end_frame": e.end_frame, "n_pos": e.n_pos,
            "kept": bool(own & kept_orders), "kept_or_represented": bool(reps),
            "flagged_any": bool(own & flagged), "flagged_type": bool(typed),
            "flagged_via_rep": bool(reps & flagged),
            "observed": bool(own & observed), "cited": bool(own & cited),
            "first_flag_offset": (min(by_order[o]["row"] for o in own & flagged) - e.start_row) if own & flagged else None,
        })
    ev = pd.DataFrame(ev_rows)
    steps = ["kept", "kept_or_represented", "flagged_any", "flagged_type", "flagged_via_rep", "observed", "cited"]

    def recall_table(sub):
        return {s: float(sub[s].mean()) if len(sub) else None for s in steps} | {"n_events": int(len(sub))}
    recall = {"all": recall_table(ev)}
    for tier in ("P0", "P1", "P2"):
        recall[tier] = recall_table(ev[ev["tier"] == tier])
    recall["P2_lesion_only"] = recall_table(ev[(ev["tier"] == "P2") & ~ev["label"].isin(taxonomy.BLEEDING_SIGNS)])
    for lbl in ev["label"].unique():
        recall[f"label:{lbl}"] = recall_table(ev[ev["label"] == lbl])

    flagged_rows = sorted(by_order[o]["row"] for o in flagged)
    tp_flag = sum(1 for r in flagged_rows if any_path[r])
    typed_ok = sum(1 for o in flagged if frame_category(by_order[o]) in
                   {lexicon.CATEGORY[lbl] for lbl in row_labels.get(by_order[o]["row"], set())})
    fp_rows = np.array([r for r in flagged_rows if not any_path[r]])
    fp_events = len(positive_runs(fp_rows, config.DEFAULT_GAP)) if fp_rows.size else 0
    cited_rows = [by_order[o]["row"] for o in cited]
    cite_type_ok = sum(1 for o in cited if frame_category(by_order[o]) in
                       {lexicon.CATEGORY[lbl] for lbl in row_labels.get(by_order[o]["row"], set())})
    kept_pos = sum(1 for f in kept if any_path[f["row"]])
    out["R4_evidence"] = {
        "event_recall": recall,
        "flagged_frames": len(flagged),
        "flag_precision_any": tp_flag / len(flagged) if flagged else None,
        "flag_precision_type": typed_ok / len(flagged) if flagged else None,
        "flag_recall_frames": tp_flag / kept_pos if kept_pos else None,
        "kept_gt_positive_frames": kept_pos,
        "false_alarm_frames": int(fp_rows.size),
        "false_alarm_events": fp_events,
        "false_alarm_frames_per_1000_kept": 1000 * fp_rows.size / len(kept) if kept else None,
        "review_reduction_vs_kept": 1 - len(flagged) / len(kept) if kept else None,
        "review_reduction_vs_all": 1 - len(flagged) / n_total,
        "observations_passed_to_writer": len(observed),
        "flagged_dropped_by_max_observations": len(flagged) - len(observed),
        "cited_frames": len(cited),
        "citation_precision_any": sum(1 for r in cited_rows if any_path[r]) / len(cited) if cited else None,
        "citation_precision_type": cite_type_ok / len(cited) if cited else None,
        "median_first_flag_offset_rows": float(ev["first_flag_offset"].dropna().median()) if ev["first_flag_offset"].notna().any() else None,
        "predicted_finding_types": pd.Series([by_order[o].get("finding_type") for o in flagged]).value_counts().to_dict(),
    }

    # ── R5 cost / validity ───────────────────────────────────────────────────
    resp = pd.read_json(run_dir / "responses.jsonl", lines=True)
    prof = json.loads((run_dir / "profile.json").read_text())
    validity = resp.groupby("stage")["ok"].agg(["sum", "count"]).reset_index()
    out["R5_cost"] = {
        "schema_valid_rate": {r.stage: r["sum"] / r["count"] for _, r in validity.iterrows()},
        "calls": int(len(resp)),
        "prompt_tokens": int(resp["prompt_tokens"].sum()),
        "completion_tokens": int(resp["completion_tokens"].sum()),
        "cost_usd": prof["counters"].get("cost_usd_total"),
        "stage_wall_s": {k.replace("stage_", ""): v["total_s"] for k, v in prof["timings"].items() if k.startswith("stage_")},
        "errors": resp.loc[~resp["ok"], "error"].value_counts().head(5).to_dict(),
    }

    ed = run_dir / "eval"
    ed.mkdir(exist_ok=True)
    ev.to_csv(ed / "events_scored.csv", index=False)
    pd.DataFrame(line_rows).to_csv(ed / "report_lines_scored.csv", index=False)
    (ed / "metrics.json").write_text(json.dumps(out, indent=1, default=_js))
    return out


def _js(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(type(o))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run_dir = config.OUTPUT_DIR / "runs" / args.run
    setup_logging(run_dir, name="eval")
    m = evaluate(run_dir)
    log.info("R2 study: %s", {k: m["R2_findings"]["study_level_text"][k] for k in ("precision", "recall", "f1")})
    log.info("R4 event recall: %s", m["R4_evidence"]["event_recall"]["all"])


if __name__ == "__main__":
    main()
