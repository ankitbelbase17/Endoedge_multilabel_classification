"""Temporal findings read (experiment, user question 2026-11-19: "does the model lack temporal context?").

Per-frame calls never show the model the neighbouring frames. Here the kept frames are cut into
consecutive, non-overlapping windows of W frames; one call sees a whole window in temporal order and
fills the v2 fields (view, visible_evidence, section, findings) for every frame, so it can compare each
frame with its neighbours (a lesion stays attached to the mucosa; bubbles, debris and reflections move
or change). Output is a predictions.json in the galar_ml format, so eval.galar_ml_metrics scores it
unchanged.

    python -m galar_bench.pipeline.findings_window --source-run v31p1200_gpt-4.1-mini_galar_blurp10
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from galar_bench import config
from galar_bench.logging_utils import Profiler, setup_logging
from galar_bench.pipeline.galar_ml import (FINDINGS, LOOKALIKES, SECTION_VALUES, SYSTEM_V2, VALUE_TO_LABEL,
                                           VIEW_VALUES, schema)
from galar_bench.pipeline.vlm import Request, VlmSettings, make_backend

log = logging.getLogger("findings_window")

TEMPORAL = (
    " You see a short run of consecutive frames from one study, in temporal order. Use the neighbouring "
    "frames: a true lesion stays fixed to the mucosa and usually reappears in adjacent frames from a "
    "slightly different angle, while bubbles, debris, bile and light reflections move, change shape or "
    "disappear. Judge each frame on what is visible in it, using the others as context."
)


def instruction(n: int) -> str:
    defs = "\n".join(f"- {k}: {d}" for k, (_, d) in FINDINGS.items())
    looks = "\n".join(f"- {x}" for x in LOOKALIKES)
    return (
        f"The {n} images are frames 1 to {n}, in temporal order. For every frame fill: view (clear, "
        "partly_obscured, obscured); visible_evidence (one short sentence); section "
        f"({', '.join(SECTION_VALUES)}); findings (every finding from the list whose defining features are "
        "clearly visible on the mucosa in that frame, with confidence 0-1; empty list for most frames).\n"
        f"Reportable findings:\n{defs}\nCommon look-alikes that are NOT findings:\n{looks}"
    )


def window_schema(n: int) -> dict:
    frame = schema()  # section + findings
    frame = {**frame, "properties": {"view": {"type": "string", "enum": VIEW_VALUES},
                                     "visible_evidence": {"type": "string"}, **frame["properties"]},
             "required": ["view", "visible_evidence", "section", "findings"]}
    keys = [f"frame_{i}" for i in range(1, n + 1)]
    return {"type": "object", "additionalProperties": False, "required": keys, "properties": {k: frame for k in keys}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--backend", choices=["batch", "online"], default="online")
    ap.add_argument("--window", type=int, default=5)
    a = ap.parse_args()
    load_dotenv(config.PROJECT_ROOT / ".env")
    src = config.OUTPUT_DIR / "runs" / a.source_run
    name = a.run_name or a.source_run.replace("_galar_", f"_galarmlwin{a.window}_")
    run_dir = config.OUTPUT_DIR / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir, "run")
    prof = Profiler()

    src_state = json.loads((src / "run_state.json").read_text())
    frames = json.loads((src / "frames.json").read_text())
    kept = [f for f in frames if not f["is_blurry"] and not f["is_redundant"]]
    wins = [list(range(i, min(i + a.window, len(kept)))) for i in range(0, len(kept), a.window)]
    system = SYSTEM_V2 + TEMPORAL
    reqs = [Request(f"fw-{i}", system, instruction(len(idx)), [Path(kept[j]["jpeg"]).read_bytes() for j in idx],
                    window_schema(len(idx)), "findings_window", 220 * len(idx))
            for i, idx in enumerate(wins)]
    log.info("%s: %d kept frames, %d windows of %d", name, len(kept), len(wins), a.window)
    backend = make_backend(a.backend, VlmSettings(model=a.model), prof)
    with prof.time("read"):
        answers = backend.run(reqs, run_dir, "galar_read")

    preds, failed = [], 0
    for i, idx in enumerate(wins):
        res = answers[f"fw-{i}"]
        for pos, j in enumerate(idx, 1):
            f = kept[j]
            rec = {"order": f["order"], "row": f["row"], "galar_frame": f["galar_frame"], "jpeg": f["jpeg"]}
            if not res.ok:
                rec.update(status="failed", error=res.error)
                failed += 1
            else:
                d = res.data[f"frame_{pos}"]
                best: dict[str, float] = {}
                for item in d["findings"]:
                    lbl = VALUE_TO_LABEL[item["finding"]]
                    best[lbl] = max(best.get(lbl, 0.0), float(item["confidence"]))
                rec.update(status="success", section=SECTION_VALUES[d["section"]], view=d["view"],
                           visible_evidence=d["visible_evidence"],
                           findings=[{"label": k, "confidence": v} for k, v in sorted(best.items())])
            preds.append(rec)
    (run_dir / "predictions.json").write_text(json.dumps(preds, indent=0))
    state = {"config": {**src_state["config"], "source_run": a.source_run, "model": a.model, "backend": a.backend,
                        "approach": f"temporal findings read, windows of {a.window}", "window": a.window,
                        "system": system, "instruction": instruction(a.window)},
             "stage_info": {**src_state["stage_info"], "galar_read": {"read": len(preds) - failed, "failed": failed,
                                                                      "windows": len(wins)}}}
    (run_dir / "run_state.json").write_text(json.dumps(state, indent=1))
    prof.dump(run_dir / "profile.json")
    log.info("done: %d frames, %d failed; %s", len(preds), failed, prof.summary()["counters"])


if __name__ == "__main__":
    main()
