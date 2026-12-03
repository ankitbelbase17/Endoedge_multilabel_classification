"""Paths and constants. Data lives outside OneDrive (large, regenerable)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("GALAR_DATA_ROOT", "C:/Users/acer/galar_data"))

RAW_DIR = DATA_ROOT / "raw"
#: 20251215_Labels_Updated.zip, extracted. Always prefer these over the originals.
LABELS_DIR = RAW_DIR / "labels"
METADATA_CSV = RAW_DIR / "meta" / "metadata.csv"
FRAMES_DIR = DATA_ROOT / "frames"
LOG_DIR = DATA_ROOT / "logs"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
STATS_DIR = OUTPUT_DIR / "dataset_stats"
FIG_DIR = STATS_DIR / "figures"
GT_STRUCT_DIR = OUTPUT_DIR / "gt_structured"
REPORT_DIR = PROJECT_ROOT / "reports"

VIDEOS = list(range(1, 81))
#: Official Galar split: videos 61-80 (all Dippoldiswalde, PillCam) are the test set.
TEST_VIDEOS = set(range(61, 81))

#: Smoke-test video (cheapest to stream: first entry of Galar_Frames_21_to_29_2.7z).
SMOKE_VIDEO = 21

#: Default event gap tolerance in *stored frames* (CSV rows): up to this many
#: negative frames between two positives still count as one event.
DEFAULT_GAP = 3
