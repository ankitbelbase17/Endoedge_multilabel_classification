"""Compute every ground-truth-side number the benchmark needs, from Galar labels only.

No model is involved. Output: CSV/JSON tables under outputs/dataset_stats and
one structured GT findings file per video under outputs/gt_structured. These
are the denominators and floors that model runs are compared against later.

    python -m galar_bench.groundtruth.dataset_stats
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from galar_bench import config, taxonomy
from galar_bench.data.galar_labels import load_video, metadata
from galar_bench.groundtruth.events import Event, caught_by_stride, extract_events, section_runs
from galar_bench.logging_utils import Profiler, setup_logging

log = logging.getLogger("dataset_stats")

GAPS = [0, 1, 2, 3, 5, 10]
STRIDES = [1, 2, 3, 5, 10, 20, 50, 100]
BUDGETS = [100, 200, 300, 500, 1000, 2000]
ANCHOR_STRIDES = [6, 12, 30]  # repo segmentation samples every SEGMENT_STRIDE=6th kept frame
SECTION_RANK = {s: i for i, s in enumerate(taxonomy.SECTIONS)}
#: Section whose first row each landmark should sit next to.
LANDMARK_BOUNDARY = {
    "z-line": "stomach",
    "pylorus": "small intestine",
    "ampulla of vater": "small intestine",
    "ileocecal valve": "colon",
}


def _phases(stride: int, k: int = 5) -> list[int]:
    return sorted({int(round(i * stride / k)) % stride for i in range(k)}) if stride > 1 else [0]


def _caught_fraction(event: Event, stride: int) -> float:
    phases = _phases(stride)
    return float(np.mean([caught_by_stride(event.rows, stride, p) for p in phases]))


def analyse_video(video: int, prof: Profiler, max_rows: int | None = None) -> dict:
    """max_rows: restrict to the first N stored frames (partial-video runs); GT then covers only those rows."""
    meta = metadata()[video]
    with prof.time("load_csv"):
        df = load_video(video)
        if max_rows:
            df = df[df["row"] < max_rows].reset_index(drop=True)
    n = len(df)
    out: dict = {"video": video, "n": n}

    # ---- anatomy: sections, transit, re-entries --------------------------
    with prof.time("anatomy"):
        runs = section_runs(df)
        firsts = {}
        for sec, start, _ in runs:
            firsts.setdefault(sec, start)
        seq = [r[0] for r in runs]
        backward = sum(1 for a, b in zip(seq, seq[1:]) if SECTION_RANK[b] < SECTION_RANK[a])
        sec_frames = df["section"].value_counts().to_dict()
        row = {
            "video": video,
            "system": meta.system,
            "centre": meta.centre,
            "split": meta.split,
            "gender": meta.gender,
            "age": meta.age,
            "n_frames": n,
            "frame_step": int(pd.Series(np.diff(df["frame"])).mode().iat[0]) if n > 1 else 0,
            "n_index_holes": int((np.diff(df["frame"]) > pd.Series(np.diff(df["frame"])).mode().iat[0]).sum()),
            "sections_present": "|".join(s for s in taxonomy.SECTIONS if s in sec_frames),
            "first_section": seq[0],
            "last_section": seq[-1],
            "reached_colon": "colon" in sec_frames,
            "n_section_runs": len(runs),
            "n_backward_transitions": backward,
        }
        for sec in taxonomy.SECTIONS:
            row[f"frames_{sec}"] = int(sec_frames.get(sec, 0))
            row[f"first_row_{sec}"] = firsts.get(sec, np.nan)
            row[f"first_t_{sec}"] = firsts[sec] / max(n - 1, 1) if sec in firsts else np.nan
        stomach, si, colon = (firsts.get(s) for s in ("stomach", "small intestine", "colon"))
        row["gtt_rows"] = si - stomach if stomach is not None and si is not None else np.nan
        row["sbtt_rows"] = colon - si if si is not None and colon is not None else np.nan
        row["gtt_frac"] = row["gtt_rows"] / n if not np.isnan(row["gtt_rows"]) else np.nan
        row["sbtt_frac"] = row["sbtt_rows"] / n if not np.isnan(row["sbtt_rows"]) else np.nan
        out["section_runs"] = [
            {"video": video, "section": s, "start_row": a, "end_row": b, "length": b - a + 1,
             "start_t": a / max(n - 1, 1), "end_t": b / max(n - 1, 1)}
            for s, a, b in runs
        ]

    # ---- landmarks -------------------------------------------------------
    landmark_rows = []
    for lm in taxonomy.LANDMARKS:
        pos = df["row"].to_numpy()[df[lm].to_numpy() == 1]
        boundary = firsts.get(LANDMARK_BOUNDARY[lm])
        first = int(pos[0]) if pos.size else None
        landmark_rows.append({
            "video": video,
            "landmark": lm,
            "n_frames": int(pos.size),
            "n_events": len(extract_events(df, lm, config.DEFAULT_GAP)),
            "first_row": first,
            "boundary_section": LANDMARK_BOUNDARY[lm],
            "boundary_row": boundary,
            "offset_rows": (first - boundary) if first is not None and boundary is not None else None,
            "offset_frac": ((first - boundary) / n) if first is not None and boundary is not None else None,
        })
    out["landmarks"] = landmark_rows

    # ---- pathologies: frames, events, tolerance sensitivity -------------
    with prof.time("events"):
        events: list[Event] = []
        tolerance = []
        for label in taxonomy.PATHOLOGIES:
            row[f"frames_{label}"] = int(df[label].sum())
            for gap in GAPS:
                evs = extract_events(df, label, gap)
                tolerance.append({"video": video, "label": label, "gap": gap, "n_events": len(evs)})
                if gap == config.DEFAULT_GAP:
                    events.extend(evs)
        path = df[taxonomy.PATHOLOGIES].to_numpy(dtype=np.int8)
        any_path = path.max(axis=1)
        row["frames_any_pathology"] = int(any_path.sum())
        p2_cols = [taxonomy.PATHOLOGIES.index(lbl) for lbl in taxonomy.PATHOLOGIES if taxonomy.saurin(lbl) == "P2"]
        row["frames_any_P2"] = int(path[:, p2_cols].max(axis=1).sum())
        # union "any pathology" events = what the repo's binary has_anomaly is scored against
        df["_any"] = any_path
        any_events = extract_events(df, "_any", config.DEFAULT_GAP)
        row["events_any_pathology"] = len(any_events)
        row["n_events"] = len(events)
        for tier in ("P0", "P1", "P2"):
            row[f"events_{tier}"] = sum(1 for e in events if e.saurin == tier)
        row["events_P2_lesion_only"] = sum(
            1 for e in events if e.saurin == "P2" and e.label not in taxonomy.BLEEDING_SIGNS
        )
        out["events"] = events
        out["tolerance"] = tolerance

    # ---- anatomy-conditioned pathology (frames by section) --------------
    with prof.time("joint"):
        joint = df.groupby("section")[taxonomy.PATHOLOGIES].sum()
        out["joint_frames"] = [
            {"video": video, "section": sec, "label": lbl, "frames": int(joint.at[sec, lbl])}
            for sec in joint.index for lbl in taxonomy.PATHOLOGIES if joint.at[sec, lbl] > 0
        ]
        out["cooc"] = (path.T.astype(np.int64) @ path.astype(np.int64))

    # ---- sampling ceilings ----------------------------------------------
    with prof.time("sampling"):
        samp = []
        for stride in STRIDES:
            for e in events:
                samp.append({"video": video, "system": meta.system.split()[0], "mode": "stride", "value": stride, "label": e.label,
                             "saurin": e.saurin, "caught": _caught_fraction(e, stride)})
        for budget in BUDGETS:
            stride = max(1, n // budget)
            for e in events:
                samp.append({"video": video, "system": meta.system.split()[0], "mode": "budget", "value": budget, "label": e.label,
                             "saurin": e.saurin, "caught": _caught_fraction(e, stride)})
        out["sampling"] = samp
        anchor = []
        for stride in ANCHOR_STRIDES:
            for sec in taxonomy.SECTIONS:
                rows_sec = df["row"].to_numpy()[df["section"].to_numpy() == sec]
                if rows_sec.size:
                    anchor.append({"video": video, "stride": stride, "section": sec,
                                   "detectable": float(np.mean([caught_by_stride(rows_sec, stride, p)
                                                                for p in _phases(stride)]))})
        out["anchor"] = anchor

    # ---- technical quality (6 videos) -----------------------------------
    if video in taxonomy.QUALITY_VIDEOS:
        with prof.time("quality"):
            view = df[taxonomy.TECHNICAL_VIEW].to_numpy()
            vs = view.sum(axis=1)
            q = {"video": video, "n": n, "view_rows_sum_0": int((vs == 0).sum()), "view_rows_sum_ge2": int((vs >= 2).sum())}
            for col in taxonomy.TECHNICAL_VIEW + taxonomy.TECHNICAL_ARTIFACT:
                q[col] = int(df[col].sum())
            out["quality"] = q
            strat = []
            for vcol in taxonomy.TECHNICAL_VIEW:
                mask = df[vcol].to_numpy() == 1
                for lbl in taxonomy.PATHOLOGIES + ["_any"]:
                    k = int(df.loc[mask, lbl].sum())
                    if k:
                        strat.append({"video": video, "view": vcol, "label": lbl, "frames": k})
            out["quality_strat"] = strat
            out["quality_section"] = [
                {"video": video, "section": sec, "frames": int((df["section"] == sec).sum()),
                 **{c: int(df.loc[df["section"] == sec, c].sum())
                    for c in taxonomy.TECHNICAL_VIEW + taxonomy.TECHNICAL_ARTIFACT}}
                for sec in taxonomy.SECTIONS if (df["section"] == sec).any()
            ]

    # ---- structured GT report skeleton (repo template: sections -> findings)
    findings: dict[str, list] = defaultdict(list)
    for (sec, lbl), group in _group_events(events).items():
        findings[sec].append({
            "label": lbl,
            "saurin": taxonomy.saurin(lbl),
            "repo_finding_type": taxonomy.REPO_FINDING_TYPE[lbl],
            "n_events": len(group),
            "n_pos_frames": int(sum(e.n_pos for e in group)),
            "frames": [[e.start_frame, e.end_frame] for e in group],
        })
    out["gt_struct"] = {
        "video": video,
        "system": meta.system,
        "split": meta.split,
        "n_frames": n,
        "event_gap_rows": config.DEFAULT_GAP,
        "sections_visited": [s for s in taxonomy.SECTIONS if s in sec_frames],
        "reached_colon": bool(row["reached_colon"]),
        "transit_rows": {"gastric": _num(row["gtt_rows"]), "small_bowel": _num(row["sbtt_rows"])},
        "landmarks_first_frame": {
            r["landmark"]: (int(df["frame"].iat[r["first_row"]]) if r["first_row"] is not None else None)
            for r in landmark_rows
        },
        "findings_by_section": {s: findings[s] for s in taxonomy.SECTIONS if s in findings},
        "study_labels": sorted({e.label for e in events}),
        "study_saurin_max": max((e.saurin for e in events), default="none"),
    }
    row["n_sections_with_findings"] = len(findings)
    row["n_section_findings"] = sum(len(v) for v in findings.values())
    row["n_study_labels"] = len({e.label for e in events})
    out["video_row"] = row
    df = df.drop(columns="_any")
    return out


def _num(x):
    """NaN -> None so JSON stays valid (json.dumps writes bare NaN otherwise)."""
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else int(x)


def _group_events(events: list[Event]) -> dict[tuple[str, str], list[Event]]:
    grouped: dict[tuple[str, str], list[Event]] = defaultdict(list)
    for e in sorted(events, key=lambda e: (SECTION_RANK[e.section], e.start_row)):
        grouped[(e.section, e.label)].append(e)
    return grouped


def _q(values, qs=(0.25, 0.5, 0.75)):
    arr = np.asarray(values, dtype=float)
    return [float(np.quantile(arr, q)) if arr.size else np.nan for q in qs]


def summarise(results: list[dict]) -> dict:
    videos = pd.DataFrame([r["video_row"] for r in results])
    events = pd.DataFrame([e.as_row() for r in results for e in r["events"]])
    events = events.merge(videos[["video", "system", "split"]], on="video")
    tol = pd.DataFrame([t for r in results for t in r["tolerance"]])
    joint_frames = pd.DataFrame([j for r in results for j in r["joint_frames"]])
    landmarks = pd.DataFrame([lm for r in results for lm in r["landmarks"]])
    sec_runs = pd.DataFrame([s for r in results for s in r["section_runs"]])
    samp = pd.DataFrame([s for r in results for s in r["sampling"]])
    anchor = pd.DataFrame([a for r in results for a in r["anchor"]])
    cooc = sum(r["cooc"] for r in results)

    tables: dict[str, pd.DataFrame] = {"videos": videos, "events": events, "section_runs": sec_runs,
                                       "landmarks_per_video": landmarks}

    # -- per-class summary --------------------------------------------------
    total_frames = int(videos["n_frames"].sum())
    rows = []
    for lbl in taxonomy.PATHOLOGIES:
        ev = events[events["label"] == lbl]
        fr = int(videos[f"frames_{lbl}"].sum())
        pos_v = videos[videos[f"frames_{lbl}"] > 0]
        rec = {
            "label": lbl,
            "saurin": taxonomy.saurin(lbl),
            "bleeding_sign": lbl in taxonomy.BLEEDING_SIGNS,
            "repo_finding_type": taxonomy.REPO_FINDING_TYPE[lbl],
            "finetune_reach": taxonomy.FINETUNE_REACH[lbl][0],
            "frames": fr,
            "frame_prevalence": fr / total_frames,
            "videos_pos": len(pos_v),
            "videos_pos_trainval": int((pos_v["split"] == "trainval").sum()),
            "videos_pos_test": int((pos_v["split"] == "test").sum()),
            "events": len(ev),
            "events_test": int((ev["split"] == "test").sum()) if len(ev) else 0,
        }
        for system_key, system_mask in (("pillcam", ev["system"].str.startswith("PillCam")),
                                        ("olympus", ev["system"].str.startswith("Olympus"))) if len(ev) else []:
            spans = ev.loc[system_mask, "span_rows"]
            q1, med, q3 = _q(spans)
            rec[f"events_{system_key}"] = int(system_mask.sum())
            rec[f"span_median_{system_key}"] = med
            rec[f"span_iqr_{system_key}"] = f"{q1:.0f}-{q3:.0f}" if spans.size else ""
        if len(ev):
            rec["span_max"] = int(ev["span_rows"].max())
            rec["frac_events_span_le1"] = float((ev["span_rows"] <= 1).mean())
            rec["frac_events_span_le2"] = float((ev["span_rows"] <= 2).mean())
            rec["frac_events_span_le3"] = float((ev["span_rows"] <= 3).mean())
            rec["frac_events_span_3_15"] = float(ev["span_rows"].between(3, 15).mean())
            rec["sections"] = "; ".join(f"{k}:{v}" for k, v in ev["section"].value_counts().items())
            rec["frac_multi_section"] = float(ev["multi_section"].mean())
        rows.append(rec)
    classes = pd.DataFrame(rows)
    tables["class_summary"] = classes

    # -- tolerance sensitivity ---------------------------------------------
    tables["event_tolerance"] = tol.groupby(["label", "gap"])["n_events"].sum().unstack("gap").reset_index()

    # -- anatomy-conditioned joint -----------------------------------------
    jf = joint_frames.groupby(["section", "label"])["frames"].sum().unstack("label", fill_value=0)
    je = events.groupby(["section", "label"]).size().unstack("label", fill_value=0)
    jv = events.groupby(["section", "label"])["video"].nunique().unstack("label", fill_value=0)
    order = [s for s in taxonomy.SECTIONS if s in set(jf.index) | set(je.index)]
    present = [lbl for lbl in taxonomy.PATHOLOGIES if lbl in je.columns]
    tables["joint_frames"] = jf.reindex(index=order, columns=present, fill_value=0).reset_index()
    tables["joint_events"] = je.reindex(index=order, columns=present, fill_value=0).reset_index()
    tables["joint_videos"] = jv.reindex(index=order, columns=present, fill_value=0).reset_index()
    # (section, finding) pairs as the anatomy-conditioned label space actually populated
    pairs = events.groupby(["section", "label"]).agg(
        events=("video", "size"), videos=("video", "nunique"), frames=("n_pos_frames", "sum")
    ).reset_index()
    pairs["saurin"] = pairs["label"].map(taxonomy.saurin)
    tables["anatomy_pathology_pairs"] = pairs.sort_values(["section", "events"], ascending=[True, False])

    # -- co-occurrence --------------------------------------------------------
    cooc_df = pd.DataFrame(cooc, index=taxonomy.PATHOLOGIES, columns=taxonomy.PATHOLOGIES)
    keep = [lbl for lbl in taxonomy.PATHOLOGIES if cooc_df.at[lbl, lbl] > 0]
    tables["cooccurrence_frames"] = cooc_df.loc[keep, keep].reset_index(names="label")

    # -- landmarks ----------------------------------------------------------------
    lm_rows = []
    for lm in taxonomy.LANDMARKS:
        sub = landmarks[landmarks["landmark"] == lm]
        off = sub["offset_rows"].dropna().astype(float)
        lm_rows.append({
            "landmark": lm,
            "finetune_reach": taxonomy.FINETUNE_REACH[lm][0],
            "frames": int(sub["n_frames"].sum()),
            "videos_with_label": int((sub["n_frames"] > 0).sum()),
            "events": int(sub["n_events"].sum()),
            "boundary_section": taxonomy_boundary(lm),
            "videos_with_boundary": int(sub["boundary_row"].notna().sum()),
            "offset_rows_median": float(off.median()) if off.size else np.nan,
            "offset_rows_abs_median": float(off.abs().median()) if off.size else np.nan,
            "frac_within_10_rows": float((off.abs() <= 10).mean()) if off.size else np.nan,
        })
    tables["landmarks"] = pd.DataFrame(lm_rows)

    # -- transit ----------------------------------------------------------------
    tr = []
    for key in ("gtt", "sbtt"):
        for system in ("PillCam", "Olympus", "all"):
            sub = videos if system == "all" else videos[videos["system"].str.startswith(system)]
            vals = sub[f"{key}_rows"].dropna()
            fr = sub[f"{key}_frac"].dropna()
            q1, med, q3 = _q(vals)
            f1, fmed, f3 = _q(fr)
            tr.append({"measure": key.upper(), "system": system, "videos": int(vals.size),
                       "rows_median": med, "rows_q1": q1, "rows_q3": q3,
                       "frac_median": fmed, "frac_q1": f1, "frac_q3": f3})
    tables["transit"] = pd.DataFrame(tr)

    # -- sampling ceilings -------------------------------------------------------
    def ceiling(group_cols):
        g = samp.groupby(["mode", "value", *group_cols])["caught"].mean().reset_index()
        return g
    s_all = samp.groupby(["mode", "value"])["caught"].mean().reset_index().assign(group="all events")
    s_tier = ceiling(["saurin"]).rename(columns={"saurin": "group"})
    s_lbl = ceiling(["label"]).rename(columns={"label": "group"})
    s_sys = ceiling(["system"]).rename(columns={"system": "group"})
    s_sys["group"] = "system:" + s_sys["group"]
    tables["sampling_ceiling"] = pd.concat([s_all, s_tier, s_lbl, s_sys], ignore_index=True)
    # per-video event recall ceiling at the default budgets (macro over videos)
    per_video = samp[samp["mode"] == "budget"].groupby(["value", "video"])["caught"].mean().groupby("value").mean()
    tables["sampling_ceiling_video_macro"] = per_video.reset_index().rename(columns={"caught": "macro_video_recall_ceiling"})
    tables["anchor_ceiling"] = anchor.groupby(["stride", "section"])["detectable"].mean().unstack("section").reset_index()

    # -- section run lengths (first visits) ---------------------------------------
    first_visit = sec_runs.sort_values("start_row").groupby(["video", "section"]).first().reset_index()
    sr = []
    for sec in taxonomy.SECTIONS:
        sub = first_visit[first_visit["section"] == sec]["length"]
        allv = sec_runs[sec_runs["section"] == sec].groupby("video")["length"].sum()
        q1, med, q3 = _q(allv)
        sr.append({"section": sec, "videos_present": int(allv.size), "frames_total": int(allv.sum()),
                   "frames_per_video_median": med, "frames_per_video_q1": q1, "frames_per_video_q3": q3,
                   "videos_le_6_frames": int((allv <= 6).sum()),
                   "first_visit_median_len": float(sub.median()) if sub.size else np.nan})
    tables["section_lengths"] = pd.DataFrame(sr)

    # -- quality -------------------------------------------------------------------
    qrows = [r["quality"] for r in results if "quality" in r]
    if qrows:
        tables["quality_videos"] = pd.DataFrame(qrows)
        tables["quality_pathology_by_view"] = pd.DataFrame(
            [s for r in results for s in r.get("quality_strat", [])]
        ).groupby(["view", "label"])["frames"].sum().unstack("view", fill_value=0).reset_index()
        qs = pd.DataFrame([s for r in results for s in r.get("quality_section", [])])
        qs = qs.groupby("section")[["frames", *taxonomy.TECHNICAL_VIEW, *taxonomy.TECHNICAL_ARTIFACT]].sum()
        qs["good_view_frac"] = qs["good view"] / qs["frames"]
        tables["quality_by_section"] = qs.reindex([s for s in taxonomy.SECTIONS if s in qs.index]).reset_index()

    # -- study level -------------------------------------------------------------------
    study = []
    for lbl in [*taxonomy.PATHOLOGIES, "any P2", "any P2 lesion (no bleeding sign)", "any P1", "any P0"]:
        if lbl.startswith("any"):
            if "lesion" in lbl:
                col = videos["events_P2_lesion_only"] > 0
            else:
                col = videos[f"events_{lbl.split()[1]}"] > 0
        else:
            col = videos[f"frames_{lbl}"] > 0
        study.append({"finding": lbl, "videos_pos": int(col.sum()), "videos_neg": int((~col).sum()),
                      "pos_trainval": int((col & (videos["split"] == "trainval")).sum()),
                      "pos_test": int((col & (videos["split"] == "test")).sum()),
                      "prevalence": float(col.mean())})
    tables["study_level"] = pd.DataFrame(study)

    # -- report-level denominators --------------------------------------------------------
    tables["report_denominators"] = videos[[
        "video", "system", "split", "n_frames", "n_sections_with_findings", "n_section_findings",
        "n_study_labels", "n_events", "events_P0", "events_P1", "events_P2", "events_P2_lesion_only",
        "events_any_pathology", "frames_any_pathology",
    ]]

    # -- trivial floors ---------------------------------------------------------------
    any_prev = videos["frames_any_pathology"].sum() / total_frames
    si_share = videos["frames_small intestine"].sum() / total_frames
    sec_acc_video = (videos[[f"frames_{s}" for s in taxonomy.SECTIONS]].max(axis=1) / videos["n_frames"]).mean()
    f1_si = 2 * si_share / (1 + si_share)
    floors = {
        "frame_any_pathology_prevalence": any_prev,
        "all_normal_frame_accuracy": 1 - any_prev,
        "section_always_small_intestine_accuracy": si_share,
        "section_always_small_intestine_macro_f1": f1_si / len(taxonomy.SECTIONS),
        "section_per_video_majority_accuracy_mean": float(sec_acc_video),
        "flag_every_frame_event_recall": 1.0,
        "flag_every_frame_review_reduction": 0.0,
        "review_reduction_if_only_positive_frames_shown": 1 - any_prev,
    }

    headline = {
        "videos": int(len(videos)),
        "frames": total_frames,
        "frames_pillcam": int(videos[videos["system"].str.startswith("PillCam")]["n_frames"].sum()),
        "frames_olympus": int(videos[videos["system"].str.startswith("Olympus")]["n_frames"].sum()),
        "systems": videos["system"].value_counts().to_dict(),
        "videos_reached_colon": int(videos["reached_colon"].sum()),
        "videos_with_backward_transitions": int((videos["n_backward_transitions"] > 0).sum()),
        "events_total": int(len(events)),
        "events_by_saurin": events["saurin"].value_counts().to_dict(),
        "events_P2_lesion_only": int(videos["events_P2_lesion_only"].sum()),
        "events_any_pathology_union": int(videos["events_any_pathology"].sum()),
        "events_test_split": int((events["split"] == "test").sum()),
        "pathologies_with_positives": int((classes["frames"] > 0).sum()),
        "pathologies_zero": classes.loc[classes["frames"] == 0, "label"].tolist(),
        "anatomy_pathology_pairs_populated": int(len(pairs)),
        "events_repo_vocab_other": int((events["label"].map(taxonomy.REPO_FINDING_TYPE) == "other").sum()),
        "events_finetune_reachable": int((events["label"].map(lambda x: taxonomy.FINETUNE_REACH[x][0]) == "yes").sum()),
        "events_finetune_partial": int((events["label"].map(lambda x: taxonomy.FINETUNE_REACH[x][0]) == "partial").sum()),
        "floors": floors,
        "event_gap_rows": config.DEFAULT_GAP,
    }
    return {"tables": tables, "headline": headline}


def taxonomy_boundary(lm: str) -> str:
    return LANDMARK_BOUNDARY[lm]


def _jsonable(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, float) and np.isnan(obj):
        return None
    raise TypeError(type(obj))


def main() -> None:
    setup_logging(config.LOG_DIR, name="dataset_stats")
    prof = Profiler()
    config.STATS_DIR.mkdir(parents=True, exist_ok=True)
    config.GT_STRUCT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for video in config.VIDEOS:
        with prof.time("video_total"):
            res = analyse_video(video, prof)
        results.append(res)
        (config.GT_STRUCT_DIR / f"{video}.json").write_text(json.dumps(res["gt_struct"], indent=1, default=_jsonable))
        log.info("video %d: %d frames, %d events", video, res["n"], len(res["events"]))
    with prof.time("summarise"):
        summary = summarise(results)
    for name, table in summary["tables"].items():
        table.to_csv(config.STATS_DIR / f"{name}.csv", index=False)
    (config.STATS_DIR / "headline.json").write_text(json.dumps(summary["headline"], indent=2, default=_jsonable))
    prof.dump(config.STATS_DIR / "profile.json")
    log.info("headline: %s", json.dumps(summary["headline"], default=_jsonable))
    log.info("profile: %s", json.dumps(prof.summary()["timings"]))


if __name__ == "__main__":
    main()
