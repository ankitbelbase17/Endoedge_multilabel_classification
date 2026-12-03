"""Static figures for the dataset PDF (matplotlib, print medium: no hover layer).

Colours come from the dataviz reference palette (validated: adjacent CVD
dE >= 9.1). Light-mode slots 3-5 are below 3:1 contrast, so every figure is
paired with a numeric table in the PDF (relief rule).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from galar_bench import config, taxonomy

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
BLUE_SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
TIER = {"P0": "#86b6ef", "P1": "#2a78d6", "P2": "#104281"}  # ordinal blue, light step >= 250
SECTION_COLOR = dict(zip(taxonomy.SECTIONS, SERIES[:5], strict=True))

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 8.5, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
})


def _save(fig, name: str) -> Path:
    config.FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIG_DIR / f"{name}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def frames_per_label(videos: pd.DataFrame) -> Path:
    groups = [("section", taxonomy.SECTIONS, SERIES[0]), ("landmark", taxonomy.LANDMARKS, SERIES[1]),
              ("pathology", taxonomy.PATHOLOGIES, SERIES[2])]
    names, values, colors = [], [], []
    for _, labels, color in groups:
        for lbl in labels:
            col = f"frames_{lbl}"
            if col in videos:
                v = int(videos[col].sum())
            else:  # landmarks are not in the video table
                continue
            names.append(lbl)
            values.append(v)
            colors.append(color)
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    y = np.arange(len(order))
    ax.barh(y, [max(values[i], 0.8) for i in order], color=[colors[i] for i in order], height=0.68,
            edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(y, [names[i] for i in order])
    ax.set_xscale("log")
    ax.set_xlabel("annotated frames (log scale)")
    for yi, i in zip(y, order, strict=True):
        ax.text(max(values[i], 0.8) * 1.15, yi, f"{values[i]:,}" if values[i] else "0", va="center",
                fontsize=7, color=INK2)
    ax.grid(axis="y", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in groups[::2]]
    ax.legend(handles, ["section", "pathology"], loc="lower right")
    ax.set_title("Frames per label, all 80 videos")
    return _save(fig, "frames_per_label")


def events_per_pathology(classes: pd.DataFrame) -> Path:
    c = classes[classes["events"] > 0].sort_values("events")
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    y = np.arange(len(c))
    ax.barh(y, c["events"], color=[TIER[t] for t in c["saurin"]], height=0.68, edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(y, c["label"])
    ax.set_xscale("log")
    ax.set_xlabel(f"GT events (gap tolerance {config.DEFAULT_GAP} frames, log scale)")
    for yi, (ev, vp) in zip(y, zip(c["events"], c["videos_pos"], strict=True), strict=True):
        ax.text(ev * 1.12, yi, f"{ev:,}  ({vp} videos)", va="center", fontsize=7, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=TIER[t]) for t in ("P0", "P1", "P2")],
              ["P0 no bleeding potential", "P1 uncertain", "P2 high"], loc="lower right")
    ax.set_title("Lesion events per pathology, coloured by Saurin tier")
    return _save(fig, "events_per_pathology")


def joint_heatmap(joint_events: pd.DataFrame) -> Path:
    m = joint_events.set_index("section")
    data = m.to_numpy(dtype=float)
    cmap = LinearSegmentedColormap.from_list("blue", ["#f4f8fd", *BLUE_SEQ])
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    ax.imshow(np.log10(data + 1), cmap=cmap, aspect="auto")
    ax.set_xticks(range(data.shape[1]), m.columns, rotation=35, ha="right")
    ax.set_yticks(range(data.shape[0]), m.index)
    ax.grid(False)
    vmax = np.log10(data.max() + 1)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = int(data[i, j])
            ax.text(j, i, f"{v:,}" if v else "·", ha="center", va="center", fontsize=6.8,
                    color="white" if np.log10(v + 1) > 0.6 * vmax else INK)
    ax.set_title("Anatomy-conditioned pathology: GT events per (section, finding)")
    for spine in ax.spines.values():
        spine.set_visible(False)
    return _save(fig, "joint_section_pathology")


def section_timelines(section_runs: pd.DataFrame, videos: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 8.0))
    vids = videos.sort_values("video")["video"].tolist()
    for yi, v in enumerate(vids):
        runs = section_runs[section_runs["video"] == v]
        for _, r in runs.iterrows():
            ax.barh(yi, max(r["end_t"] - r["start_t"], 0.002), left=r["start_t"],
                    color=SECTION_COLOR[r["section"]], height=0.78, linewidth=0)
    ax.set_yticks(range(len(vids)), [str(v) for v in vids], fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("normalised position in recording (0 = first stored frame, 1 = last)")
    ax.set_ylabel("video")
    ax.grid(axis="y", visible=False)
    ax.axhline(59.5, color=INK2, linewidth=0.8, linestyle="--")
    ax.text(1.005, 60, "test split (61-80)", fontsize=6.5, color=INK2, va="top")
    ax.axhline(37.5, color=GRID, linewidth=0.8)
    ax.axhline(59.5 - 0.0, color=INK2, linewidth=0.8, linestyle="--")
    ax.text(1.005, 38, "Olympus (39-60)", fontsize=6.5, color=INK2, va="top")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=SECTION_COLOR[s]) for s in taxonomy.SECTIONS],
              taxonomy.SECTIONS, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.035), fontsize=7.5)
    ax.set_title("Section timeline per video", pad=22)
    return _save(fig, "section_timelines")


def sampling_ceiling(samp: pd.DataFrame) -> Path:
    b = samp[samp["mode"] == "budget"]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    for color, group, label in ((SERIES[0], "system:PillCam", "PillCam"), (SERIES[1], "system:Olympus", "Olympus"),
                                (SERIES[2], "all events", "all events")):
        g = b[b["group"] == group].sort_values("value")
        ax.plot(g["value"], g["caught"], color=color, linewidth=2, marker="o", markersize=4.5)
        ax.text(g["value"].iloc[-1] * 1.08, g["caught"].iloc[-1], label, color=INK2, va="center", fontsize=7.5)
    ax.set_xscale("log")
    ax.set_xticks([100, 200, 300, 500, 1000, 2000], ["100", "200", "300", "500", "1k", "2k"])
    ax.set_ylim(0, 0.75)
    ax.set_xlim(85, 3300)
    ax.set_xlabel("frames analysed per video (uniform sampling)")
    ax.set_ylabel("max. reachable event recall")
    ax.set_title("Event-recall ceiling under a per-video frame budget")
    return _save(fig, "sampling_ceiling")


def span_ecdf(events: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    for color, sys_name in ((SERIES[0], "PillCam"), (SERIES[1], "Olympus")):
        s = np.sort(events.loc[events["system"].str.startswith(sys_name), "span_rows"].to_numpy())
        ax.step(s, np.arange(1, s.size + 1) / s.size, where="post", color=color, linewidth=2,
                label=f"{sys_name} ({s.size:,} events)")
    ax.legend(loc="lower right")
    ax.axvspan(3, 15, color=GRID, alpha=0.6, linewidth=0)
    ax.text(6.7, 0.05, "3-15 frames\n(guide's typical span)", ha="center", fontsize=6.8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlabel("event span in stored frames (log)")
    ax.set_ylabel("cumulative share of events")
    ax.set_title("How long is a lesion event?")
    return _save(fig, "event_span_ecdf")


def study_prevalence(study: pd.DataFrame) -> Path:
    s = study[~study["finding"].str.startswith("any") & (study["videos_pos"] > 0)].sort_values("videos_pos")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    y = np.arange(len(s))
    ax.barh(y, s["pos_trainval"], color=SERIES[0], height=0.66, edgecolor=SURFACE, linewidth=1, label="videos 1-60")
    ax.barh(y, s["pos_test"], left=s["pos_trainval"], color=SERIES[1], height=0.66, edgecolor=SURFACE,
            linewidth=1, label="test videos 61-80")
    for yi, tot in zip(y, s["videos_pos"], strict=True):
        ax.text(tot + 0.6, yi, str(tot), va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, s["finding"])
    ax.set_xlabel("videos (patients) with the finding")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Study-level positives per finding")
    return _save(fig, "study_prevalence")


def video_timeline(video: int, section_runs: pd.DataFrame, events: pd.DataFrame, n_frames: int) -> Path:
    runs = section_runs[section_runs["video"] == video]
    ev = events[events["video"] == video]
    labels = [lbl for lbl in taxonomy.PATHOLOGIES if lbl in set(ev["label"])]
    fig, ax = plt.subplots(figsize=(7.2, 0.6 + 0.42 * (len(labels) + 1)))
    for _, r in runs.iterrows():
        ax.barh(0, r["end_row"] - r["start_row"] + 1, left=r["start_row"], color=SECTION_COLOR[r["section"]],
                height=0.7, linewidth=0)
    for i, lbl in enumerate(labels, start=1):
        sub = ev[ev["label"] == lbl]
        for _, e in sub.iterrows():
            ax.barh(i, max(e["span_rows"], 12), left=e["start_row"], color=TIER[e["saurin"]], height=0.55, linewidth=0)
    ax.set_yticks(range(len(labels) + 1), ["section", *labels])
    ax.invert_yaxis()
    ax.set_xlim(0, n_frames)
    ax.set_xlabel("stored-frame row (events drawn min. 12 rows wide for visibility)")
    ax.grid(axis="y", visible=False)
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=SECTION_COLOR[s]) for s in taxonomy.SECTIONS], taxonomy.SECTIONS,
              ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.45), fontsize=7)
    ax.set_title(f"Video {video}: sections and GT lesion events", pad=26)
    return _save(fig, f"video_{video}_timeline")


def frame_strip(video: int, picks: list[tuple[int, str]]) -> Path | None:
    tiles = []
    for frame, caption in picks:
        path = config.FRAMES_DIR / str(video) / f"frame_{frame:06d}.PNG"
        if path.exists():
            tiles.append((Image.open(path).convert("RGB"), caption))
    if not tiles:
        return None
    fig, axes = plt.subplots(1, len(tiles), figsize=(1.45 * len(tiles), 1.75))
    for ax, (img, caption) in zip(np.atleast_1d(axes), tiles, strict=True):
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(caption, fontsize=6.3, fontweight="normal", color=INK2)
    return _save(fig, f"video_{video}_frames")
