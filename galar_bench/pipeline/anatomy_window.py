"""Sliding-window anatomy calls (experiment, user request 2026-11-19).

After blur/duplicate filtering, the kept frames are cut into overlapping windows of W consecutive
frames (stride S). Each call sees one window, in temporal order, and returns the section of every
frame in it. Every kept frame receives about W/S votes; its section is the majority vote and the
vote fractions are stored as section probabilities (used by eval.postprocess "monotone").

    python -m galar_bench.pipeline.anatomy_window --source-run v31p1200_gpt-4.1-mini_galar_blurp10

Output: <run>/anatomy.json  {order: {"section", "probs", "votes"}}; score with
    eval.galar_ml_metrics --run <galarml run> --post '{"anatomy_source": "<this run>"}'
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv

from galar_bench import config
from galar_bench.logging_utils import Profiler, setup_logging
from galar_bench.pipeline.galar_ml import SECTION_VALUES
from galar_bench.pipeline.vlm import Request, VlmSettings, make_backend

log = logging.getLogger("anatomy_window")

SYSTEM = (
    "You are a gastroenterologist reading video capsule endoscopy (VCE) images. A swallowed capsule camera "
    "travels forward from the mouth through the oesophagus, stomach and small intestine to the colon. "
    "You see a short run of consecutive frames from one study, in temporal order, and record which section "
    "of the gastrointestinal tract each frame shows. Within such a short run the section usually stays the "
    "same or moves forward once. Use the whole run: the mucosa in neighbouring frames helps with frames where "
    "the view is poor."
)


def instruction(n: int) -> str:
    return (
        f"The {n} images are frames 1 to {n}, in this order. For each frame give its section "
        f"({', '.join(SECTION_VALUES)}). Cues: villi = small intestine; gastric rugae or a wide lumen with "
        "smooth pink mucosa = stomach; haustra or faecal content = colon; pale squamous lining = oesophagus."
    )


def schema(n: int) -> dict:
    keys = [f"frame_{i}" for i in range(1, n + 1)]
    return {"type": "object", "additionalProperties": False, "required": keys,
            "properties": {k: {"type": "string", "enum": list(SECTION_VALUES)} for k in keys}}


def windows(n: int, w: int, s: int) -> list[list[int]]:
    starts = list(range(0, max(n - w, 0) + 1, s))
    if starts[-1] + w < n:
        starts.append(n - w)
    return [list(range(a, min(a + w, n))) for a in starts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--backend", choices=["batch", "online"], default="online")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    load_dotenv(config.PROJECT_ROOT / ".env")
    src = config.OUTPUT_DIR / "runs" / a.source_run
    name = a.run_name or a.source_run.replace("_galar_", f"_anatw{a.window}s{a.stride}_")
    run_dir = config.OUTPUT_DIR / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir, "run")
    prof = Profiler()

    frames = json.loads((src / "frames.json").read_text())
    kept = [f for f in frames if not f["is_blurry"] and not f["is_redundant"]]
    wins = windows(len(kept), a.window, a.stride)
    log.info("%s: %d kept frames, %d windows (w=%d, s=%d)", name, len(kept), len(wins), a.window, a.stride)
    reqs = [Request(f"aw-{i}", SYSTEM, instruction(len(idx)), [Path(kept[j]["jpeg"]).read_bytes() for j in idx],
                    schema(len(idx)), "anatomy_window", 40 + 12 * len(idx))
            for i, idx in enumerate(wins)]
    backend = make_backend(a.backend, VlmSettings(model=a.model), prof)
    with prof.time("anatomy_window"):
        answers = backend.run(reqs, run_dir, "anatomy_window")

    votes: dict[int, list[str]] = {f["order"]: [] for f in kept}
    failed = 0
    for i, idx in enumerate(wins):
        res = answers[f"aw-{i}"]
        if not res.ok:
            failed += 1
            continue
        for pos, j in enumerate(idx, 1):
            votes[kept[j]["order"]].append(SECTION_VALUES[res.data[f"frame_{pos}"]])
    out = {}
    for o, v in votes.items():
        if not v:
            continue
        c = Counter(v)
        out[o] = {"section": c.most_common(1)[0][0], "votes": v,
                  "probs": {s: c.get(s, 0) / len(v) for s in SECTION_VALUES.values()}}
    (run_dir / "anatomy.json").write_text(json.dumps(out))
    (run_dir / "run_state.json").write_text(json.dumps({"config": {
        "source_run": a.source_run, "model": a.model, "backend": a.backend, "window": a.window, "stride": a.stride,
        "system": SYSTEM, "instruction": instruction(a.window)},
        "info": {"windows": len(wins), "failed": failed, "frames_with_votes": len(out)}}, indent=1))
    prof.dump(run_dir / "profile.json")
    log.info("done: %d windows, %d failed; %s", len(wins), failed, prof.summary()["counters"])


if __name__ == "__main__":
    main()
