"""Render a structured GT findings file into the endostudio report template.

Deterministic, no LLM: section lines and impression are templated from the
annotation-derived events, so the ground truth can never contain a claim the
annotations do not support. Shape mirrors endostudio ``Report``:
sections[landmark -> lines], impression, recommendation.

The recommendation is NOT derivable from frame labels; it is left empty and
excluded from GT scoring.
"""

from __future__ import annotations

import json
from pathlib import Path

from galar_bench import config, taxonomy

PHRASE = {
    "ulcer": "Ulceration",
    "polyp": "Polypoid lesion",
    "active bleeding": "Active bleeding",
    "blood": "Luminal blood",
    "erythema": "Erythema",
    "erosion": "Erosion",
    "angiectasia": "Angiectasia",
    "IBD": "Inflammatory (IBD-type) mucosa",
    "foreign body": "Foreign body",
    "esophagitis": "Esophagitis",
    "varices": "Varices",
    "hematin": "Hematin (digested blood)",
    "celiac": "Celiac-pattern mucosa",
    "cancer": "Mass lesion suspicious for neoplasia",
    "lymphangioectasis": "Lymphangiectasia",
}
TIER_ORDER = {"P2": 0, "P1": 1, "P0": 2}


def _line(f: dict) -> str:
    first, last = f["frames"][0][0], f["frames"][-1][1]
    episodes = f"{f['n_events']} episode{'s' if f['n_events'] != 1 else ''}"
    span = f"frame {first:,}" if first == last else f"frames {first:,}-{last:,}"
    return (f"{PHRASE[f['label']]} in {episodes} ({span}; {f['n_pos_frames']} positive frames; "
            f"Saurin {f['saurin']}).")


def render(gt: dict) -> dict:
    sections = []
    for sec in taxonomy.SECTIONS:
        items = gt["findings_by_section"].get(sec)
        if not items:
            continue
        items = sorted(items, key=lambda f: (TIER_ORDER[f["saurin"]], -f["n_events"]))
        sections.append({"section": sec, "repo_segments": taxonomy.REPO_SEGMENTS[sec],
                         "lines": [_line(f) for f in items]})

    by_tier: dict[str, list[str]] = {"P2": [], "P1": [], "P0": []}
    for sec, items in gt["findings_by_section"].items():
        for f in items:
            by_tier[f["saurin"]].append(f"{f['label']} ({sec})")
    parts = [f"{tier}: " + ", ".join(sorted(v)) for tier, v in by_tier.items() if v]
    transit = gt["transit_rows"]
    n = gt["n_frames"]
    t_parts = []
    if transit.get("gastric") is not None:
        t_parts.append(f"gastric transit {int(transit['gastric']):,} frames ({transit['gastric'] / n:.1%} of recording)")
    if transit.get("small_bowel") is not None:
        t_parts.append(f"small-bowel transit {int(transit['small_bowel']):,} frames "
                       f"({transit['small_bowel'] / n:.1%})")
    impression = (
        ("Findings by bleeding potential - " + "; ".join(parts) + ". " if parts else
         "No pathology annotated. ")
        + ("Complete study: capsule reached the colon. " if gt["reached_colon"] else
           "Incomplete study: capsule did not reach the colon. ")
        + ("; ".join(t_parts).capitalize() + "." if t_parts else "")
    )
    return {
        "video": gt["video"],
        "sections": sections,
        "impression": impression.strip(),
        "recommendation": "",  # not derivable from annotations; excluded from GT scoring
        "study_labels": gt["study_labels"],
        "study_saurin_max": gt["study_saurin_max"],
    }


def load_and_render(video: int, max_rows: int | None = None) -> dict:
    """Full-video GT from outputs/gt_structured; with max_rows, recomputed on the first N stored frames."""
    if max_rows:
        from galar_bench.groundtruth.dataset_stats import analyse_video
        from galar_bench.logging_utils import Profiler
        rep = render(analyse_video(video, Profiler(), max_rows=max_rows)["gt_struct"])
        # completeness is an artefact of truncation, not a property of the study
        rep["impression"] = rep["impression"].replace(
            "Incomplete study: capsule did not reach the colon.",
            f"Partial recording: first {max_rows:,} stored frames only.")
        return rep
    gt = json.loads((config.GT_STRUCT_DIR / f"{video}.json").read_text())
    return render(gt)


def main() -> None:
    out = config.OUTPUT_DIR / "gt_reports"
    out.mkdir(parents=True, exist_ok=True)
    for video in config.VIDEOS:
        (out / f"{video}.json").write_text(json.dumps(load_and_render(video), indent=1))


if __name__ == "__main__":
    main()
