"""DB-free mirror of endostudio celery_worker stages.

Each function reproduces the corresponding repo stage's logic (file noted);
Mongo documents become plain dicts in ``frames`` (list ordered by ``order``).
Deviations from the repo are listed in ``DEVIATIONS`` and printed in reports.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

from PIL import Image

from galar_bench.pipeline import prompts as P
from galar_bench.pipeline.imaging import blur_score, decode, hamming, whash
from galar_bench.pipeline.vlm import Request

log = logging.getLogger("stages")

# Repo defaults (celery_worker/worker/config.py)
SAMPLE_FPS = 2.0
FRAME_MAX_EDGE = 1024
FRAME_JPEG_QUALITY = 85
BLUR_THRESHOLD = 60.0
HAMMING_THRESHOLD = 8
SEGMENT_STRIDE = 6
MIN_SEGMENT_FRAMES = 2
MAX_OBSERVATIONS = 15  # stages/report.py

DEVIATIONS = [
    "Input is Galar's stored-frame PNG sequence, not a video: every stored frame is used (Galar frames are "
    "already de-duplicated captures; there is no fps to resample at). Frames are re-encoded to JPEG q85 with "
    "PIL (repo: ffmpeg mjpeg at -q:v from quality 85); 512 px frames need no resize.",
    "No MongoDB/S3/Celery: state is kept in run-dir files; calls go through the same request shape.",
    "Frame-analysis finding_type enum = Galar vocabulary (user-approved Approach 1); all prompt text verbatim.",
    "VLM = gpt-4.1-mini: the repo default gpt-4.1-nano is deprecated by OpenAI (404).",
    "Blur gate: variant 'repo' keeps BLUR_THRESHOLD=60; variant 'p10' (user-approved) drops the blurriest 10% "
    "of each video (label-free percentile), because 60 discards most capsule frames.",
    "Clinical indication is not in Galar; the summary prompt receives a fixed neutral indication.",
    "Segmentation and frame analysis may be sent through the OpenAI Batch API (identical request bodies).",
]
INDICATION = "Not provided (research dataset; no clinical indication recorded)"


# ── extract (stages/extract.py) ─────────────────────────────────────────────
def jpeg_bytes(png_path: Path) -> bytes:
    image = Image.open(png_path).convert("RGB")
    if max(image.size) > FRAME_MAX_EDGE:
        image.thumbnail((FRAME_MAX_EDGE, FRAME_MAX_EDGE))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=FRAME_JPEG_QUALITY)
    return buf.getvalue()


def extract(frame_index: list[tuple[int, int, Path]], jpeg_dir: Path) -> list[dict]:
    """frame_index: (row, galar_frame, png_path). JPEGs cached in jpeg_dir (shared by all models)."""
    jpeg_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for order, (row, galar_frame, png) in enumerate(frame_index):
        jpath = jpeg_dir / f"{galar_frame:06d}.jpg"
        if jpath.exists():
            jpeg = jpath.read_bytes()
        else:
            jpeg = jpeg_bytes(png)
            jpath.write_bytes(jpeg)
        image = decode(jpeg)
        frames.append({
            "order": order, "row": row, "galar_frame": galar_frame, "jpeg": str(jpath),
            "timestamp_seconds": order / SAMPLE_FPS, "width": image.width, "height": image.height,
            "blur_score": blur_score(image), "whash": whash(image),
        })
        if (order + 1) % 1000 == 0:
            log.info("extract: %d/%d", order + 1, len(frame_index))
    return frames


# ── preprocess (stages/preprocess.py) ───────────────────────────────────────
def blur_threshold(frames: list[dict], mode: str) -> float:
    """repo: fixed BLUR_THRESHOLD. pNN: label-free per-video percentile (drop the blurriest NN%)."""
    if mode == "repo":
        return BLUR_THRESHOLD
    if mode.startswith("p"):
        import numpy as np
        return float(np.percentile([f["blur_score"] or 0.0 for f in frames], float(mode[1:])))
    raise ValueError(mode)


def preprocess(frames: list[dict], mode: str = "repo") -> dict:
    threshold = blur_threshold(frames, mode)
    kept_hash = kept_order = None
    blurry = redundant = 0
    for f in frames:
        f["is_blurry"] = (f["blur_score"] or 0.0) < threshold
        if f["is_blurry"]:
            f["is_redundant"] = False
            f["redundant_of"] = None
            blurry += 1
            continue
        duplicate = kept_hash is not None and f["whash"] is not None and hamming(f["whash"], kept_hash) <= HAMMING_THRESHOLD
        f["is_redundant"] = duplicate
        f["redundant_of"] = kept_order if duplicate else None
        if duplicate:
            redundant += 1
        else:
            kept_hash, kept_order = f["whash"], f["order"]
    return {"sampled": len(frames), "blurry": blurry, "redundant": redundant,
            "kept": len(frames) - blurry - redundant, "blur_mode": mode, "blur_threshold": threshold}


def kept(frames: list[dict]) -> list[dict]:
    return [f for f in frames if not f["is_blurry"] and not f["is_redundant"]]


# ── segment (stages/segment.py) ─────────────────────────────────────────────
def anchor_indexes(count: int, stride: int) -> list[int]:
    indexes = list(range(0, count, stride))
    if indexes[-1] != count - 1:
        indexes.append(count - 1)
    return indexes


def smooth(anchors: list[tuple[int, str]]) -> list[tuple[int, str]]:
    if len(anchors) < 3:
        return anchors
    smoothed = list(anchors)
    for position in range(1, len(anchors) - 1):
        before = anchors[position - 1][1]
        after = anchors[position + 1][1]
        if before == after and anchors[position][1] != before:
            smoothed[position] = (anchors[position][0], before)
    return smoothed


def nearest(anchors: list[tuple[int, str]], index: int) -> str:
    return min(anchors, key=lambda anchor: abs(anchor[0] - index))[1]


def collapse(frames: list[dict]) -> list[tuple[str, int, int]]:
    runs: list[tuple[str, int, int]] = []
    for position, frame in enumerate(frames):
        if runs and runs[-1][0] == frame["landmark"]:
            landmark, start, _ = runs.pop()
            runs.append((landmark, start, position))
        else:
            runs.append((frame["landmark"], position, position))
    return runs


def merge_short(runs: list[tuple[str, int, int]], minimum: int) -> list[tuple[str, int, int]]:
    if len(runs) < 2:
        return runs
    merged = [runs[0]]
    for landmark, start, end in runs[1:]:
        length = end - start + 1
        previous = merged[-1]
        if length < minimum:
            merged[-1] = (previous[0], previous[1], end)
        elif previous[0] == landmark:
            merged[-1] = (landmark, previous[1], end)
        else:
            merged.append((landmark, start, end))
    return merged


def segmentation_requests(kept_frames: list[dict]) -> tuple[list[int], list[Request]]:
    landmarks = P.CAPSULE_LANDMARKS
    instruction = P.segmentation_instruction(landmarks)
    schema = P.segmentation_schema(landmarks)
    idx = anchor_indexes(len(kept_frames), SEGMENT_STRIDE)
    reqs = [Request(f"seg-{kept_frames[i]['order']}", P.SEGMENTATION_SYSTEM, instruction,
                    [Path(kept_frames[i]["jpeg"]).read_bytes()], schema, "landmark", 60) for i in idx]
    return idx, reqs


def apply_segmentation(kept_frames: list[dict], idx: list[int], answers: dict) -> list[dict]:
    anchors, confidences = [], {}
    for i in idx:
        res = answers[f"seg-{kept_frames[i]['order']}"]
        if not res.ok:  # repo: an anchor failure fails the whole stage
            raise RuntimeError(f"segmentation anchor {i} failed: {res.error}")
        anchors.append((i, res.data["landmark"]))
        confidences[i] = float(res.data["confidence"])
        kept_frames[i]["anchor_landmark"] = res.data["landmark"]
        kept_frames[i]["anchor_confidence"] = float(res.data["confidence"])
    anchors = smooth(anchors)
    for position, frame in enumerate(kept_frames):
        frame["landmark"] = nearest(anchors, position)
    runs = merge_short(collapse(kept_frames), MIN_SEGMENT_FRAMES)
    conf = sum(confidences.values()) / len(confidences)
    return [{"landmark": lm, "start_order": kept_frames[s]["order"], "end_order": kept_frames[e]["order"],
             "start_row": kept_frames[s]["row"], "end_row": kept_frames[e]["row"], "confidence": conf}
            for lm, s, e in runs]


# ── analyse (stages/analyse.py) ─────────────────────────────────────────────
def analysis_requests(kept_frames: list[dict], vocab: list[str]) -> list[Request]:
    schema = P.frame_analysis_schema(vocab)
    return [Request(f"ana-{f['order']}", P.FRAME_ANALYSIS_SYSTEM,
                    P.frame_analysis_instruction(f["landmark"] or "gastrointestinal tract"),
                    [Path(f["jpeg"]).read_bytes()], schema, "frame_analysis", 200) for f in kept_frames]


def apply_analysis(kept_frames: list[dict], answers: dict, vocab: list[str]) -> dict:
    analysed = failed = 0
    for f in kept_frames:
        res = answers[f"ana-{f['order']}"]
        if not res.ok:
            f["status"] = "failed"
            f["error"] = res.error
            failed += 1
            continue
        a = res.data
        f["has_anomaly"] = bool(a["has_anomaly"])
        f["confidence"] = float(a["confidence"])
        if f["has_anomaly"]:
            ft = a["finding_type"]
            f["finding_type"] = ft if ft in vocab else "other"  # repo: unknown -> OTHER
            f["label"] = a["label"].strip() or "Abnormality"
            f["description"] = a["description"].strip() or None
        else:
            f["finding_type"] = f["label"] = f["description"] = None
        f["status"] = "success"
        analysed += 1
    return {"analysed": analysed, "failed": failed}


# ── report (stages/report.py) ───────────────────────────────────────────────
def group(kept_frames: list[dict]) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for f in kept_frames:
        if f.get("has_anomaly") and f.get("description") and f.get("landmark"):
            grouped.setdefault(f["landmark"], []).append(f)
    return dict(sorted(grouped.items(), key=lambda item: P.ANATOMICAL_ORDER[item[0]]))


def span_of(phrase: str, text: str) -> tuple[int, int]:
    cleaned = phrase.strip()
    start = text.find(cleaned)
    if not cleaned or start < 0:
        return (0, len(text))
    return (start, start + len(cleaned))


def line(sentence: dict, sources: list[dict]) -> dict | None:
    text = sentence["text"].strip()
    if not text:
        return None
    citations, cited, claimed = [], [], set()
    for citation in sentence["citations"]:
        index = citation["observation"]
        if not 0 <= index < len(sources):
            continue
        frame = sources[index]
        cited.append(frame)
        span = span_of(citation["phrase"], text)
        if span in claimed:
            continue
        claimed.add(span)
        citations.append({"span": span, "order": frame["order"], "row": frame["row"],
                          "galar_frame": frame["galar_frame"], "phrase": citation["phrase"]})
    confidences = [f["confidence"] for f in cited if f.get("confidence") is not None]
    return {"text": text, "citations": citations, "cited_orders": sorted({f["order"] for f in cited}),
            "confidence": min(confidences) if confidences else None}


def report_requests(kept_frames: list[dict]) -> tuple[dict, list[Request]]:
    grouped = {lm: srcs[:MAX_OBSERVATIONS] for lm, srcs in group(kept_frames).items()}
    reqs = [Request(f"rep-{lm}", P.REPORT_SYSTEM, P.report_instruction(lm, [f["description"] for f in srcs]), [],
                    P.REPORT_SCHEMA, "report_section", 1500) for lm, srcs in grouped.items()]
    return grouped, reqs


def apply_report(grouped: dict, answers: dict) -> list[dict]:
    sections = []
    for lm, sources in grouped.items():
        res = answers[f"rep-{lm}"]
        if not res.ok:  # repo: exception fails the report stage
            raise RuntimeError(f"report section {lm} failed: {res.error}")
        lines = [ln for ln in (line(s, sources) for s in res.data["sentences"]) if ln]
        if lines:
            sections.append({"landmark": lm, "lines": lines, "observation_orders": [f["order"] for f in sources]})
    return sections


def summary_request(sections: list[dict]) -> Request | None:
    if not sections:
        return None
    recorded = {s["landmark"]: [ln["text"] for ln in s["lines"]] for s in sections}
    return Request("summary", P.SUMMARY_SYSTEM, P.summary_instruction(P.CAPSULE_PROCEDURE, INDICATION, recorded), [],
                   P.SUMMARY_SCHEMA, "report_summary", 500)
