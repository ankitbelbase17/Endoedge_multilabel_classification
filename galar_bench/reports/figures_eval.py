"""Figures for the model benchmark PDF (static, print)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from galar_bench import config, taxonomy
from galar_bench.eval.report_metrics import LANDMARK_TO_SECTION
from galar_bench.reports.figures import INK2, SECTION_COLOR, SERIES, SURFACE, _save

STEP_LABELS = {"kept": "kept after\npreprocess", "kept_or_represented": "kept or\nrepresented",
               "flagged_any": "flagged\n(any type)", "flagged_type": "flagged\n(right type)",
               "observed": "passed to\nreport writer", "cited": "cited in\nreport"}


def funnel(metrics: dict[str, dict], name: str) -> Path:
    steps = list(STEP_LABELS)
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    width = 0.8 / len(metrics)
    x = np.arange(len(steps))
    for i, (label, m) in enumerate(metrics.items()):
        vals = [m["R4_evidence"]["event_recall"]["all"][s] for s in steps]
        bars = ax.bar(x + (i - (len(metrics) - 1) / 2) * width, vals, width * 0.92, color=SERIES[i], label=label)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.0%}", ha="center", fontsize=6.8, color=INK2)
    ax.set_xticks(x, [STEP_LABELS[s] for s in steps], fontsize=7.2)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("share of GT lesion events")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    ax.set_title("Where GT lesion events are lost along the pipeline")
    return _save(fig, name)


def section_tracks(video: int, gt_section: np.ndarray, runs: dict[str, Path], name: str) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 0.7 + 0.45 * (len(runs) + 1)))
    n = len(gt_section)

    def draw(y, rows, secs):
        start = 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or secs[i] != secs[start]:
                end = rows[i] if i < len(rows) else n
                ax.barh(y, end - rows[start], left=rows[start], color=SECTION_COLOR[secs[start]], height=0.62,
                        linewidth=0)
                start = i
    draw(0, np.arange(n), gt_section)
    labels = ["ground truth"]
    for j, (label, run_dir) in enumerate(runs.items(), start=1):
        frames = json.loads((run_dir / "frames.json").read_text())
        kept = [f for f in frames if not f["is_blurry"] and not f["is_redundant"] and f.get("landmark")]
        draw(j, np.array([f["row"] for f in kept]), [LANDMARK_TO_SECTION[f["landmark"]] for f in kept])
        labels.append(label)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, n)
    ax.set_xlabel("stored-frame row")
    ax.grid(axis="y", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=SECTION_COLOR[s]) for s in taxonomy.SECTIONS], taxonomy.SECTIONS,
              ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.5), fontsize=7)
    ax.set_title(f"Video {video}: predicted anatomy vs ground truth", pad=24)
    return _save(fig, name)


def cited_strip(run_dir: Path, name: str, max_tiles: int = 8) -> Path | None:
    man_path = run_dir / "intermediary" / "manifest.json"
    if not man_path.exists():
        return None
    manifest = json.loads(man_path.read_text())[:max_tiles]
    if not manifest:
        return None
    fig, axes = plt.subplots(1, len(manifest), figsize=(1.05 * len(manifest), 1.6))
    for ax, m in zip(np.atleast_1d(axes), manifest, strict=True):
        ax.imshow(Image.open(run_dir / "intermediary" / m["file"]))
        ax.set_axis_off()
        ax.set_title(f"{m['galar_frame']}\n{m['finding_type']}", fontsize=5.8, color=INK2, fontweight="normal")
    fig.patch.set_facecolor(SURFACE)
    return _save(fig, name)


__all__ = ["funnel", "section_tracks", "cited_strip", "config"]
