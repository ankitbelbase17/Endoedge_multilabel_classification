"""Load Galar per-frame label CSVs into a normalised frame table.

Normalisation (each is reported in the dataset PDF):
- Column set is the union across videos; the five technical columns exist only
  in videos 5, 8, 9, 13, 14, 22 and are NaN (= not annotated) elsewhere, never 0.
- ``section`` string is the source of truth for anatomy. In the updated labels
  video 6 row 0 has section='esophagus' but an all-zero one-hot.
- ``row`` = 0-based position in the stored-frame sequence. Gaps/tolerances are
  measured in rows, because the ``frame`` index steps by 5 (PillCam) or 1
  (Olympus) and has a few holes.
- ``t`` = row / (n_rows - 1), the normalised position in the recording. Galar
  publishes no frame rate, so absolute time cannot be recovered.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from galar_bench import config, taxonomy


@dataclass(frozen=True)
class VideoMeta:
    video: int
    system: str
    gender: str
    age: int
    split: str  # "trainval" | "test"
    centre: str


@lru_cache
def metadata() -> dict[int, VideoMeta]:
    out = {}
    with open(config.METADATA_CSV, newline="") as handle:
        for row in csv.DictReader(handle):
            row = {k.strip(): v.strip() for k, v in row.items()}
            video = int(row["File Name"])
            test = video in config.TEST_VIDEOS
            out[video] = VideoMeta(
                video=video,
                system=row["Capsule System"],
                gender=row["Gender"],
                age=int(row["Age"]),
                split="test" if test else "trainval",
                # Paper: test set (61-80) is entirely Dippoldiswalde; train/val from Dresden.
                centre="Dippoldiswalde" if test else "Dresden",
            )
    return out


ALL_BINARY = (
    taxonomy.LANDMARKS
    + taxonomy.SECTIONS
    + taxonomy.PATHOLOGIES
    + taxonomy.TECHNICAL_VIEW
    + taxonomy.TECHNICAL_ARTIFACT
)


def load_video(video: int) -> pd.DataFrame:
    df = pd.read_csv(config.LABELS_DIR / f"{video}.csv")
    for column in ALL_BINARY:
        if column in df.columns:
            df[column] = df[column].astype("int8")
        else:
            df[column] = np.nan  # not annotated in this video
    df["section"] = df["section"].astype(str).str.strip()
    unknown = set(df["section"]) - set(taxonomy.SECTIONS)
    if unknown:
        raise ValueError(f"video {video}: unknown section values {unknown}")
    df["row"] = np.arange(len(df), dtype=np.int32)
    df["t"] = df["row"] / max(len(df) - 1, 1)
    df["video"] = video
    return df[["video", "row", "frame", "t", "section", *ALL_BINARY]]
