"""Group per-frame positives into lesion events (benchmark Tier A).

An event of label L is a maximal run of L-positive rows in which consecutive
positives are separated by at most ``gap`` negative rows. Each event keeps its
positive rows so detection can be scored as "at least one predicted-positive
frame among the event's positive frames".
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from galar_bench import taxonomy


@dataclass
class Event:
    video: int
    label: str
    start_row: int
    end_row: int
    start_frame: int
    end_frame: int
    n_pos: int
    section: str  # majority section over positive rows
    sections: tuple[str, ...]  # all sections touched
    start_t: float
    end_t: float
    rows: np.ndarray = field(repr=False)

    @property
    def span(self) -> int:
        return self.end_row - self.start_row + 1

    @property
    def saurin(self) -> str:
        return taxonomy.saurin(self.label) if self.label in taxonomy.SAURIN else "-"

    def as_row(self) -> dict:
        return {
            "video": self.video,
            "label": self.label,
            "saurin": self.saurin,
            "bleeding_sign": self.label in taxonomy.BLEEDING_SIGNS,
            "section": self.section,
            "multi_section": len(self.sections) > 1,
            "start_row": self.start_row,
            "end_row": self.end_row,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "span_rows": self.span,
            "n_pos_frames": self.n_pos,
            "start_t": round(self.start_t, 5),
            "end_t": round(self.end_t, 5),
        }


def positive_runs(positive_rows: np.ndarray, gap: int) -> list[np.ndarray]:
    if positive_rows.size == 0:
        return []
    breaks = np.where(np.diff(positive_rows) > gap + 1)[0] + 1
    return np.split(positive_rows, breaks)


def extract_events(df: pd.DataFrame, label: str, gap: int) -> list[Event]:
    column = df[label]
    if column.isna().all():
        return []
    rows = df["row"].to_numpy()[column.to_numpy() == 1]
    frames = df["frame"].to_numpy()
    sections = df["section"].to_numpy()
    ts = df["t"].to_numpy()
    events = []
    for run in positive_runs(rows, gap):
        secs = Counter(sections[run])
        events.append(
            Event(
                video=int(df["video"].iat[0]),
                label=label,
                start_row=int(run[0]),
                end_row=int(run[-1]),
                start_frame=int(frames[run[0]]),
                end_frame=int(frames[run[-1]]),
                n_pos=int(run.size),
                section=secs.most_common(1)[0][0],
                sections=tuple(sorted(secs)),
                start_t=float(ts[run[0]]),
                end_t=float(ts[run[-1]]),
                rows=run,
            )
        )
    return events


def section_runs(df: pd.DataFrame) -> list[tuple[str, int, int]]:
    """Contiguous (section, start_row, end_row) runs, no gap tolerance."""
    values = df["section"].to_numpy()
    change = np.flatnonzero(values[1:] != values[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change - 1, [len(values) - 1]])
    return [(str(values[s]), int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def caught_by_stride(rows: np.ndarray, stride: int, phase: int) -> bool:
    """True if a uniform sampler (every ``stride``-th row from ``phase``) hits a positive row."""
    return bool(np.any((rows - phase) % stride == 0))
