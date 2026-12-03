"""Ground truth vs GPT numbers for the Galar multi-finding frame read (Approach 1b).

The model only looked at the frames kept by preprocessing. Its per-frame answers are
propagated to the frames de-duplicated onto them (whash) and left empty on blurry frames;
then the SAME event extraction (gap 3 rows) and the SAME report template used for the
ground truth are applied to the predictions. Every number is therefore computed twice
with identical code: once on Galar annotations, once on GPT's answers.

    python -m galar_bench.eval.galar_ml_metrics --run v21p2982_gpt-4.1-mini_galarml_blurp10
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

from galar_bench import config, taxonomy
from galar_bench.data.galar_labels import load_video
from galar_bench.eval import postprocess
from galar_bench.groundtruth.events import extract_events
from galar_bench.groundtruth.gt_report import render
from galar_bench.logging_utils import Profiler, setup_logging

log = logging.getLogger("eval_ml")
GAP = config.DEFAULT_GAP
MERGED = "bleeding sign"  # blood + active bleeding + hematin, as the report lexicon scores them
ENTRY_WINDOW = 15  # kept frames; predicted section entry = first frame whose next-15 majority is that section


def _prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def build_tables(run_dir, post: dict | None = None):
    state = json.loads((run_dir / "run_state.json").read_text())
    cfg = state["config"]
    src = config.OUTPUT_DIR / "runs" / cfg["source_run"]
    frames = json.loads((src / "frames.json").read_text())
    preds = {p["order"]: p for p in json.loads((run_dir / "predictions.json").read_text())}
    preds = postprocess.apply(preds, post)

    gt = load_video(cfg["video"])
    if cfg.get("max_rows"):
        gt = gt[gt["row"] < cfg["max_rows"]]
    gt = gt.sort_values("row").reset_index(drop=True)
    n = len(gt)
    assert (gt["row"].to_numpy() == np.arange(n)).all()

    row_of = {f["order"]: f["row"] for f in frames}
    status = np.array(["blurry"] * n, dtype=object)
    rep = np.full(n, -1)
    for f in frames:
        r = f["row"]
        if f["is_blurry"]:
            continue
        if f["is_redundant"]:
            status[r], rep[r] = "represented", row_of[f["redundant_of"]]
        else:
            status[r], rep[r] = "kept", r

    pred_sec_kept = {}
    pred_lab_kept: dict[int, dict[str, float]] = {}
    for o, p in preds.items():
        if p["status"] != "success":
            continue
        pred_sec_kept[row_of[o]] = p["section"]
        pred_lab_kept[row_of[o]] = {d["label"]: d["confidence"] for d in p["findings"]}

    pred = gt[["video", "row", "frame", "t"]].copy()
    sec = [pred_sec_kept.get(rep[i]) if rep[i] >= 0 else None for i in range(n)]
    pred["section"] = pd.Series(sec, dtype=object).ffill().bfill().to_numpy()
    for lbl in taxonomy.PATHOLOGIES:
        pred[lbl] = np.array([1 if rep[i] >= 0 and lbl in pred_lab_kept.get(rep[i], {}) else 0 for i in range(n)],
                             dtype=np.int8)
    for df in (gt, pred):
        df[MERGED] = df[sorted(taxonomy.BLEEDING_SIGNS)].max(axis=1).astype(np.int8)
        df["_any"] = df[taxonomy.PATHOLOGIES].max(axis=1).astype(np.int8)
    return cfg, gt, pred, status, pred_lab_kept


def _entry_rows_gt(gt: pd.DataFrame) -> dict:
    return {s: (int(gt.index[gt["section"] == s][0]) if (gt["section"] == s).any() else None) for s in taxonomy.SECTIONS}


def _entry_rows_pred(kept_rows: np.ndarray, kept_secs: list[str]) -> dict:
    out = {}
    for s in taxonomy.SECTIONS:
        out[s] = None
        for i in range(len(kept_rows)):
            window = kept_secs[i:i + ENTRY_WINDOW]
            if kept_secs[i] == s and Counter(window).most_common(1)[0][0] == s:
                out[s] = int(kept_rows[i])
                break
    return out


def _struct(video: int, df: pd.DataFrame, events: list, entries: dict, n: int) -> dict:
    """Same skeleton dataset_stats writes for the GT, so gt_report.render works on either."""
    groups: dict[tuple[str, str], list] = defaultdict(list)
    for e in events:
        groups[(e.section, e.label)].append(e)
    findings: dict[str, list] = defaultdict(list)
    for (sec, lbl), g in groups.items():
        findings[sec].append({"label": lbl, "saurin": taxonomy.saurin(lbl), "n_events": len(g),
                              "n_pos_frames": int(sum(e.n_pos for e in g)),
                              "frames": [[e.start_frame, e.end_frame] for e in g]})
    st, si, co = entries["stomach"], entries["small intestine"], entries["colon"]
    return {"video": video, "n_frames": n, "findings_by_section": dict(findings),
            "reached_colon": co is not None,
            "transit_rows": {"gastric": (si - st) if st is not None and si is not None and si > st else None,
                             "small_bowel": (co - si) if si is not None and co is not None and co > si else None},
            "study_labels": sorted({e.label for e in events}),
            "study_saurin_max": min((taxonomy.saurin(e.label) for e in events), key=lambda t: {"P2": 0, "P1": 1, "P0": 2}[t],
                                    default="none")}


def evaluate(run_name: str, post: dict | None = None, tag: str | None = None, quiet: bool = False) -> dict:
    run_dir = config.OUTPUT_DIR / "runs" / run_name
    if not quiet:
        setup_logging(run_dir, "eval_ml")
    prof = Profiler()
    with prof.time("tables"):
        cfg, gt, pred, status, pred_lab_kept = build_tables(run_dir, post)
    n = len(gt)
    kept = status == "kept"
    seen = status != "blurry"
    kept_rows = np.flatnonzero(kept)

    labels = taxonomy.PATHOLOGIES
    gt_ev = {lbl: extract_events(gt, lbl, GAP) for lbl in labels + [MERGED]}
    pr_ev = {lbl: extract_events(pred, lbl, GAP) for lbl in labels + [MERGED]}

    # ---- per finding: GT numbers | GPT numbers | agreement -------------------
    per_label, ev_rows, pe_rows = [], [], []
    for lbl in labels + [MERGED, "_any"]:
        g = gt[lbl].to_numpy() == 1
        p = pred[lbl].to_numpy() == 1
        ge = gt_ev.get(lbl) or (extract_events(gt, lbl, GAP) if lbl == "_any" else [])
        pe = pr_ev.get(lbl) or (extract_events(pred, lbl, GAP) if lbl == "_any" else [])
        if not g.any() and not p.any():
            continue
        det = [bool(p[e.rows].any()) for e in ge]
        vis = [bool(seen[e.rows].any()) for e in ge]
        gt_pos = set(np.flatnonzero(g))
        matched = [any(r2 in gt_pos for r in e.rows for r2 in range(r - GAP, r + GAP + 1)) for e in pe]
        tp, fp, fn = int((g & p & kept).sum()), int((~g & p & kept).sum()), int((g & ~p & kept).sum())
        per_label.append({
            "label": lbl, "tier": taxonomy.saurin(lbl) if lbl in taxonomy.SAURIN else ("P2" if lbl == MERGED else "-"),
            "gt_events": len(ge), "gt_pos_frames": int(g.sum()), "gt_pos_frames_kept": int((g & kept).sum()),
            "gt_sections": ", ".join(sorted({e.section for e in ge})),
            "gpt_frames_kept": int((p & kept).sum()), "gpt_episodes": len(pe),
            "gpt_sections": ", ".join(sorted({e.section for e in pe})),
            "frame_tp": tp, "frame_fp": fp, "frame_fn": fn,
            "frame_precision": tp / (tp + fp) if tp + fp else None,
            "frame_recall": tp / (tp + fn) if tp + fn else None,
            "gt_events_seen": int(sum(vis)), "gt_events_detected": int(sum(det)),
            "event_recall": sum(det) / len(ge) if ge else None,
            "gpt_episodes_matching_gt": int(sum(matched)), "gpt_false_episodes": int(len(pe) - sum(matched)),
            "episode_precision": sum(matched) / len(pe) if pe else None,
        })
        if lbl in labels:
            for e, d, v in zip(ge, det, vis, strict=True):
                ev_rows.append({**{k: x for k, x in e.as_row().items() if k != "rows"}, "seen_by_model": v,
                                "detected_same_label": d,
                                "gpt_labels_on_event": ", ".join(sorted({l2 for r in e.rows if rep_ok(status, r)
                                                                         for l2 in labels if pred[l2].iat[r]}))})
            for e, m in zip(pe, matched, strict=True):
                pe_rows.append({**{k: x for k, x in e.as_row().items() if k != "rows"}, "matches_gt": m})

    # ---- any pathology, frame level on what the model looked at -------------
    g_any, p_any = gt["_any"].to_numpy()[kept] == 1, pred["_any"].to_numpy()[kept] == 1
    tp, fp = int((g_any & p_any).sum()), int((~g_any & p_any).sum())
    fn, tn = int((g_any & ~p_any).sum()), int((~g_any & ~p_any).sum())
    any_frame = {"kept_frames": int(kept.sum()), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                 "sensitivity": tp / (tp + fn) if tp + fn else None, "specificity": tn / (tn + fp) if tn + fp else None,
                 "ppv": tp / (tp + fp) if tp + fp else None, "npv": tn / (tn + fn) if tn + fn else None,
                 "accuracy": (tp + tn) / kept.sum(), "all_normal_baseline_accuracy": (fp + tn) / kept.sum(),
                 "gt_abnormal_frames_kept": tp + fn, "gpt_abnormal_frames_kept": tp + fp,
                 "false_positive_frames_per_1000_kept": 1000 * fp / kept.sum()}

    # ---- severity tiers (events, label must match) ---------------------------
    tiers = {}
    for t in ("P0", "P1", "P2"):
        rows_t = [r for r in ev_rows if r["saurin"] == t]
        pe_t = [r for r in pe_rows if taxonomy.saurin(r["label"]) == t]
        tiers[t] = {"gt_events": len(rows_t), "detected": sum(r["detected_same_label"] for r in rows_t),
                    "event_recall": (sum(r["detected_same_label"] for r in rows_t) / len(rows_t)) if rows_t else None,
                    "gpt_episodes": len(pe_t), "gpt_false_episodes": sum(not r["matches_gt"] for r in pe_t)}

    # ---- study level and (section, finding) pairs -----------------------------
    gt_study = {lbl for lbl in labels if gt_ev[lbl]}
    pr_study = {lbl for lbl in labels if pr_ev[lbl]}
    pr_study_3 = {lbl for lbl in labels if int(pred[lbl].to_numpy()[kept].sum()) >= 3}
    gt_pairs = {(e.section, e.label) for lbl in labels for e in gt_ev[lbl]}
    pr_pairs = {(e.section, e.label) for lbl in labels for e in pr_ev[lbl]}
    gt_sec = gt["section"].to_numpy()
    pr_pairs_gtsec = {(Counter(gt_sec[e.rows]).most_common(1)[0][0], e.label) for lbl in labels for e in pr_ev[lbl]}

    def setcmp(gs, ps):
        d = _prf(len(gs & ps), len(ps - gs), len(gs - ps))
        fmt = (lambda x: f"{x[0]}: {x[1]}") if gs and isinstance(next(iter(gs | ps)), tuple) else str
        return {**d, "gt": sorted(map(fmt, gs)), "gpt": sorted(map(fmt, ps)),
                "missed": sorted(map(fmt, gs - ps)), "not_in_gt": sorted(map(fmt, ps - gs))}

    study = {"any_frame": setcmp(gt_study, pr_study), "min_3_frames": setcmp(gt_study, pr_study_3)}
    pairs = {"gpt_section": setcmp(gt_pairs, pr_pairs), "gt_section": setcmp(gt_pairs, pr_pairs_gtsec)}

    # ---- anatomy ---------------------------------------------------------------
    k_gt = gt_sec[kept]
    k_pr = np.array([pred_sec_kept for pred_sec_kept in pred["section"].to_numpy()[kept]])
    conf = pd.crosstab(pd.Series(k_gt, name="gt"), pd.Series(k_pr, name="gpt")).reindex(
        index=taxonomy.SECTIONS, columns=taxonomy.SECTIONS, fill_value=0).fillna(0).astype(int)
    per_sec = {}
    for s in taxonomy.SECTIONS:
        t_, f_, n_ = int(((k_gt == s) & (k_pr == s)).sum()), int(((k_gt != s) & (k_pr == s)).sum()), int(((k_gt == s) & (k_pr != s)).sum())
        per_sec[s] = {**_prf(t_, f_, n_), "gt_kept_frames": int((k_gt == s).sum()), "gpt_kept_frames": int((k_pr == s).sum())}
    e_gt = _entry_rows_gt(gt)
    e_pr = _entry_rows_pred(kept_rows, list(k_pr))
    anatomy = {"frame_accuracy": float((k_gt == k_pr).mean()), "per_section": per_sec,
               "confusion": conf.to_dict(orient="index"), "entry_row_gt": e_gt, "entry_row_gpt": e_pr,
               "entry_abs_err": {s: (abs(e_gt[s] - e_pr[s]) if e_gt[s] is not None and e_pr[s] is not None else None)
                                 for s in taxonomy.SECTIONS},
               "sections_visited_gt": [s for s in taxonomy.SECTIONS if (k_gt == s).any()],
               "sections_visited_gpt": [s for s in taxonomy.SECTIONS if (k_pr == s).any()]}

    # ---- the two reports, same template ------------------------------------------
    gt_struct = _struct(cfg["video"], gt, [e for lbl in labels for e in gt_ev[lbl]], e_gt, n)
    pr_struct = _struct(cfg["video"], pred, [e for lbl in labels for e in pr_ev[lbl]], e_pr, n)
    reports = {}
    for k, s in (("gt", gt_struct), ("gpt", pr_struct)):
        r = render(s)
        if cfg.get("max_rows"):
            r["impression"] = (r["impression"].replace("Incomplete study: capsule did not reach the colon.",
                                                       f"Partial recording: first {cfg['max_rows']:,} stored frames only.")
                               .replace("Complete study: capsule reached the colon.",
                                        f"Colon reached within the first {cfg['max_rows']:,} stored frames."))
        reports[k] = r

    profile = json.loads((run_dir / "profile.json").read_text())
    cost = {"calls": int(profile["counters"].get("calls_galar_read", 0)),
            "failed": int(profile["counters"].get("failed_galar_read", 0)),
            "prompt_tokens": int(profile["counters"].get("prompt_tokens_galar_read", 0)),
            "completion_tokens": int(profile["counters"].get("completion_tokens_galar_read", 0)),
            "cost_usd": profile["counters"].get("cost_usd_galar_read")}

    out = {"run": run_name, "video": cfg["video"], "model": cfg["model"], "source_run": cfg["source_run"],
           "max_rows": cfg.get("max_rows"), "blur": cfg["blur"],
           "coverage": {"frames": n, "kept": int(kept.sum()), "represented": int((status == "represented").sum()),
                        "blurry": int((status == "blurry").sum())},
           "per_label": per_label, "any_frame": any_frame, "tiers": tiers, "study": study, "pairs": pairs,
           "anatomy": anatomy, "reports": reports, "cost": cost, "post": post or {}}
    out["headline"] = headline(out)
    ev_dir = run_dir / "eval" / tag if tag else run_dir / "eval"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "metrics.json").write_text(json.dumps(out, indent=1, default=float))
    pd.DataFrame(per_label).to_csv(ev_dir / "per_label.csv", index=False)
    pd.DataFrame(ev_rows).to_csv(ev_dir / "gt_events.csv", index=False)
    pd.DataFrame(pe_rows).to_csv(ev_dir / "gpt_episodes.csv", index=False)
    conf.to_csv(ev_dir / "section_confusion.csv")
    log.info("any-pathology frames: %s", {k: any_frame[k] for k in ("sensitivity", "specificity", "ppv")})
    log.info("study: %s", {k: study["any_frame"][k] for k in ("precision", "recall")})
    log.info("anatomy accuracy %.3f; %s", anatomy["frame_accuracy"], prof.summary()["timings"])
    return out


def headline(out: dict) -> dict:
    """The numbers experiments are compared on (all event counts require the right label)."""
    pl = [r for r in out["per_label"] if r["label"] in taxonomy.PATHOLOGIES]
    ge = sum(r["gt_events"] for r in pl)
    found = sum(r["gt_events_detected"] for r in pl)
    pe = sum(r["gpt_episodes"] for r in pl)
    match = sum(r["gpt_episodes_matching_gt"] for r in pl)
    rec = found / ge if ge else None
    prec = match / pe if pe else None
    f1 = 2 * rec * prec / (rec + prec) if rec and prec else 0.0
    a = out["any_frame"]
    sp = out["study"]["any_frame"]
    return {"gt_events": ge, "events_found_right_label": found, "event_recall": rec,
            "gpt_episodes": pe, "gpt_episodes_matching": match, "episode_precision": prec, "event_f1": f1,
            "any_sens": a["sensitivity"], "any_spec": a["specificity"], "any_ppv": a["ppv"],
            "flagged_frames": a["gpt_abnormal_frames_kept"], "gt_abnormal_frames": a["gt_abnormal_frames_kept"],
            "study_precision": sp["precision"], "study_recall": sp["recall"],
            "pair_f1_gtsec": out["pairs"]["gt_section"]["f1"],
            "anatomy_acc": out["anatomy"]["frame_accuracy"], "cost_usd": out["cost"]["cost_usd"]}


def rep_ok(status: np.ndarray, r: int) -> bool:
    return status[r] != "blurry"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--post", default=None, help="post-processing config as JSON (see eval.postprocess)")
    ap.add_argument("--tag", default=None, help="write to eval/<tag>/ instead of eval/")
    a = ap.parse_args()
    out = evaluate(a.run, json.loads(a.post) if a.post else None, a.tag)
    print(json.dumps(out["headline"], indent=1, default=float))


if __name__ == "__main__":
    main()
