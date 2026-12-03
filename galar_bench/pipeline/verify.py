"""Second-read verification of flagged frames (experiment, 2026-11-19).

Every kept frame on which a galar_ml run listed at least one finding is shown again - to a
(usually stronger) model, together with the kept frames just before and after it for context - with
the first reader's labels and an explicit look-alike list. The verifier returns the findings it
confirms in the middle frame (possibly relabelled), or none.

    python -m galar_bench.pipeline.verify --run v31p1200_gpt-4.1-mini_galarml_blurp10 --model gpt-4.1

Output: <run>_verify_<model>/verdicts.json; score with --post '{"verifier": "<that run>"}'.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from dotenv import load_dotenv

from galar_bench import config
from galar_bench.logging_utils import Profiler, setup_logging
from galar_bench.pipeline.galar_ml import FINDINGS, LOOKALIKES, VALUE_TO_LABEL
from galar_bench.pipeline.vlm import Request, VlmSettings, make_backend

log = logging.getLogger("verify")
LABEL_TO_VALUE = {v: k for k, v in VALUE_TO_LABEL.items()}

SYSTEM = (
    "You are a senior gastroenterologist double-checking findings in video capsule endoscopy (VCE) frames. "
    "A first reader flagged a frame. In capsule studies most such flags turn out to be look-alikes (bile, "
    "bubbles, debris, folds, reflections, normal mucosa). Confirm a finding only if its defining features are "
    "clearly visible on the mucosa of the flagged frame."
)


def instruction(flagged: list[str], n_images: int, centre: int) -> str:
    defs = "\n".join(f"- {k}: {d}" for k, (_, d) in FINDINGS.items())
    looks = "\n".join(f"- {x}" for x in LOOKALIKES)
    ctx = (f"You see {n_images} consecutive frames in temporal order; the flagged frame is image {centre}. "
           "The other images are context only." if n_images > 1 else "You see the flagged frame.")
    return (
        f"{ctx}\nThe first reader listed: {', '.join(flagged)}.\n"
        "1. observation: one sentence on what the flagged frame actually shows.\n"
        "2. findings: the findings from the list below that you confirm in the flagged frame (you may correct "
        "the label). Return an empty list if it is a look-alike or normal.\n"
        f"Findings:\n{defs}\nLook-alikes that are NOT findings:\n{looks}"
    )


def schema() -> dict:
    return {"type": "object", "additionalProperties": False, "required": ["observation", "findings"],
            "properties": {"observation": {"type": "string"},
                           "findings": {"type": "array", "items": {"type": "string", "enum": list(FINDINGS)}}}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="galar_ml run whose flagged frames are verified")
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--backend", choices=["batch", "online"], default="online")
    ap.add_argument("--context", type=int, default=1, help="kept frames on each side shown as context")
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args()
    load_dotenv(config.PROJECT_ROOT / ".env")
    base = config.OUTPUT_DIR / "runs" / a.run
    name = a.run_name or f"{a.run}_verify_{a.model}_c{a.context}"
    run_dir = config.OUTPUT_DIR / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir, "run")
    prof = Profiler()

    preds = json.loads((base / "predictions.json").read_text())
    ok = [p for p in preds if p["status"] == "success"]
    flagged = [i for i, p in enumerate(ok) if p["findings"]]
    log.info("%s: %d flagged of %d read frames", name, len(flagged), len(ok))
    reqs, meta = [], {}
    for i in flagged:
        lo, hi = max(0, i - a.context), min(len(ok), i + a.context + 1)
        imgs = [Path(ok[j]["jpeg"]).read_bytes() for j in range(lo, hi)]
        labels = [LABEL_TO_VALUE[d["label"]] for d in ok[i]["findings"]]
        cid = f"vf-{ok[i]['order']}"
        reqs.append(Request(cid, SYSTEM, instruction(labels, len(imgs), i - lo + 1), imgs, schema(),
                            "verify_finding", 300))
        meta[cid] = (ok[i]["order"], [d["label"] for d in ok[i]["findings"]])
    backend = make_backend(a.backend, VlmSettings(model=a.model), prof)
    with prof.time("verify"):
        answers = backend.run(reqs, run_dir, "verify")
    verdicts, failed = [], 0
    for cid, (order, labels) in meta.items():
        res = answers[cid]
        if not res.ok:  # failed verification keeps the first reader's answer
            failed += 1
            verdicts.append({"order": order, "flagged": labels, "confirmed": labels, "observation": None,
                             "error": res.error})
            continue
        conf = sorted({VALUE_TO_LABEL[v] for v in res.data["findings"]})
        verdicts.append({"order": order, "flagged": labels, "confirmed": conf,
                         "observation": res.data["observation"]})
    (run_dir / "verdicts.json").write_text(json.dumps(verdicts, indent=0))
    (run_dir / "run_state.json").write_text(json.dumps({"config": {
        "base_run": a.run, "model": a.model, "backend": a.backend, "context": a.context, "system": SYSTEM},
        "info": {"flagged": len(flagged), "failed": failed,
                 "confirmed_frames": sum(bool(v["confirmed"]) for v in verdicts)}}, indent=1))
    prof.dump(run_dir / "profile.json")
    log.info("done: %d verified, %d confirmed, %d failed; %s", len(verdicts),
             sum(bool(v["confirmed"]) for v in verdicts), failed, prof.summary()["counters"])


if __name__ == "__main__":
    main()
