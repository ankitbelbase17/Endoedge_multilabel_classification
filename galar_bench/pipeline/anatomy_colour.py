"""Label-free stomach -> small-intestine boundary from colour/texture (experiment, 2026-11-19).

Small-bowel frames are bile-stained (yellow-orange, much less blue relative to red) and show villous
texture; gastric frames are pink-red with more blue. Over the kept frames of one video we compute six
simple statistics inside the circular field of view (mean R, G, B, G/R, B/R, mean |Laplacian|),
standardise them, and fit ONE change point (least squares, two segments). The change point is accepted
as the pylorus only if mean B/R drops by more than 20% across it; otherwise the whole sequence keeps
the model's own sections.

Rule fixed on the dev videos (video 1: the change point lands on the annotated entry row 625, B/R
0.60 -> 0.32; video 31, no transition: B/R 0.58 on both sides) before any use on the test video.
Limitation: one boundary only. Partial recordings here never reach the colon; a full-video version
needs a second change point (small intestine -> colon).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image

FEATURES = ["R", "G", "B", "G/R", "B/R", "texture"]
MIN_BR_DROP = 0.20
#: a stretch without boundary is gastric if its mean B/R is at least this (midpoint of video-1 stomach 0.60
#: and small bowel 0.32; dev video 31, all gastric: 0.58)
STOMACH_MIN_BR = 0.45


@lru_cache(maxsize=None)
def frame_features(jpeg: str) -> tuple[float, ...]:
    im = np.asarray(Image.open(jpeg).convert("RGB").resize((128, 128)), dtype=np.float32) / 255
    yy, xx = np.mgrid[:128, :128]
    m = (yy - 64) ** 2 + (xx - 64) ** 2 < 56 ** 2
    r, g, b = im[..., 0][m], im[..., 1][m], im[..., 2][m]
    grey = im.mean(2)
    lap = -4 * grey[1:-1, 1:-1] + grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
    return (float(r.mean()), float(g.mean()), float(b.mean()), float((g / (r + 1e-3)).mean()),
            float((b / (r + 1e-3)).mean()), float(np.abs(lap).mean()))


def change_point(jpegs: list[str]) -> dict:
    """Best single change point over the kept-frame sequence and whether it is accepted as the pylorus."""
    x = np.array([frame_features(j) for j in jpegs])
    n = len(x)
    if n < 30:
        return {"index": None, "accepted": False, "n": n}
    z = (x - x.mean(0)) / (x.std(0) + 1e-9)
    c1, c2 = np.cumsum(z, 0), np.cumsum(z ** 2, 0)
    lo = max(10, n // 20)
    best_k, best_c = None, np.inf
    for k in range(lo, n - 10):
        left = (c2[k - 1] - c1[k - 1] ** 2 / k).sum()
        right = ((c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (n - k)).sum()
        if left + right < best_c:
            best_k, best_c = k, left + right
    br = x[:, FEATURES.index("B/R")]
    before, after = float(br[:best_k].mean()), float(br[best_k:].mean())
    drop = 1 - after / before if before else 0.0
    return {"index": int(best_k), "br_before": before, "br_after": after, "br_drop": drop,
            "accepted": bool(drop > MIN_BR_DROP), "n": n}


def sections(jpegs: list[str], model_secs: list[str]) -> tuple[list[str], dict]:
    """Stomach before / small intestine after an accepted change point; otherwise one organ, gastric or small
    bowel by its mean B/R. Frames the model placed in the mouth or oesophagus before the first frame it called
    stomach keep that answer in both cases."""
    cp = change_point(jpegs)
    first_stomach = next((i for i, s in enumerate(model_secs) if s == "stomach"), 0)
    if not cp["accepted"]:  # no boundary: one organ after the entry frames, named by its colour
        x = np.array([frame_features(j) for j in jpegs])
        br = float(x[first_stomach:, FEATURES.index("B/R")].mean()) if len(x) else 1.0
        organ = "stomach" if br >= STOMACH_MIN_BR else "small intestine"
        cp["organ_br"] = br
        return [s if i < first_stomach and s in ("mouth", "esophagus") else organ
                for i, s in enumerate(model_secs)], cp
    out = []
    for i, s in enumerate(model_secs):
        if i >= cp["index"]:
            out.append("small intestine")
        elif i < first_stomach and s in ("mouth", "esophagus"):
            out.append(s)
        else:
            out.append("stomach")
    return out, cp
