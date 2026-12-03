"""Approach 1b: Galar-aware multi-finding frame read (user-requested, 2026-11-19).

The repo analysis call asks for ONE finding_type per frame and tells the model the
(predicted) landmark. Here, for every frame that survived preprocessing in a source
run, the model gets the report-relevant Galar fields as options and returns:

  section   - one of the five Galar sections (mouth .. colon)
  findings  - every reportable pathology it sees (empty list if none), each with a
              confidence. Only the 15 Galar pathologies are options: they are exactly
              what the final report lists. Technical labels (bubbles, dirt, view
              quality) are not report content and are named as non-findings instead.

No landmark is injected into the prompt. Same request shape as the repo calls
(json_schema strict, temperature 0, seed 7).

    python -m galar_bench.pipeline.galar_ml --source-run v21p2982_gpt-4.1-mini_galar_blurp10
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path

from dotenv import load_dotenv

from galar_bench import config
from galar_bench.logging_utils import Profiler, setup_logging
from galar_bench.pipeline.vlm import Request, VlmSettings, make_backend

log = logging.getLogger("galar_ml")

#: model-facing value -> (Galar label, one-line visual definition given to the model)
FINDINGS: dict[str, tuple[str, str]] = {
    "ulcer": ("ulcer", "mucosal break with depth, usually a white or yellow fibrin base, often with a red rim"),
    "erosion": ("erosion", "small superficial mucosal break (flat white or red spot or streak) without depth"),
    "erythema": ("erythema", "patch or area of mucosal redness without a mucosal break"),
    "angiectasia": ("angiectasia", "flat, bright red, sharply demarcated vascular lesion (punctate or fern-like), a few mm"),
    "polyp": ("polyp", "raised or protruding mucosal lesion, pedunculated or sessile"),
    "mass": ("cancer", "large, irregular, ulcerated or infiltrating tumour-like lesion"),
    "varices": ("varices", "dilated, tortuous, bluish submucosal veins"),
    "active_bleeding": ("active bleeding", "fresh red blood visibly flowing or oozing from a point"),
    "blood": ("blood", "fresh red blood in the lumen or on the mucosa without a visible active source"),
    "hematin": ("hematin", "dark brown or black altered (digested) blood or clot"),
    "lymphangiectasia": ("lymphangioectasis", "scattered white spots or white-tipped, swollen villi (dilated lacteals)"),
    "inflammation_ibd": ("IBD", "inflammatory bowel-disease type mucosa: oedema, aphthae, multiple ulcers, cobblestoning"),
    "esophagitis": ("esophagitis", "inflamed oesophageal mucosa: red streaks, erosions or exudate in the oesophagus"),
    "celiac": ("celiac", "villous atrophy: scalloped folds, mosaic pattern, fissured or flattened mucosa"),
    "foreign_body": ("foreign body", "an ingested non-food object (tablet, retained capsule, coin, plastic)"),
}
VALUE_TO_LABEL = {k: v[0] for k, v in FINDINGS.items()}
SECTION_VALUES = {"mouth": "mouth", "esophagus": "esophagus", "stomach": "stomach",
                  "small_intestine": "small intestine", "colon": "colon"}

SYSTEM = (
    "You are a gastroenterologist reading single frames from a video capsule endoscopy study. "
    "For each frame you record which section of the gastrointestinal tract it shows and which "
    "reportable findings are visible. Report only what is visible in this frame."
)


def instruction() -> str:
    defs = "\n".join(f"- {k}: {d}" for k, (_, d) in FINDINGS.items())
    return (
        "1. section: the part of the gastrointestinal tract this frame shows "
        f"({', '.join(SECTION_VALUES)}).\n"
        "2. findings: list every finding from the list below that is clearly visible in this frame, "
        "each with your confidence between 0 and 1. A frame can have several findings. "
        "If none is visible, return an empty list.\n"
        f"Reportable findings:\n{defs}\n"
        "Not findings - never list them: bubbles, mucus, bile, food residue, faecal material, debris, "
        "light reflections, blur, normal folds or villi."
    )


def schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "section": {"type": "string", "enum": list(SECTION_VALUES)},
            "findings": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"finding": {"type": "string", "enum": list(FINDINGS)},
                                   "confidence": {"type": "number"}},
                    "required": ["finding", "confidence"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["section", "findings"],
        "additionalProperties": False,
    }


# ── prompt v2 (experiment, 2026-11-19): evidence first, view quality, explicit look-alikes ──────────
# Written from general capsule-endoscopy knowledge and from the v1 false-positive classes; tuned on the
# DEV video only, never on the test frames.
SYSTEM_V2 = (
    "You are a gastroenterologist reading single frames from a video capsule endoscopy study. "
    "For each frame you record how well the mucosa can be seen, what is visible, which section of the "
    "gastrointestinal tract it shows and which reportable findings are present. "
    "In a capsule study the great majority of frames are normal: reportable findings appear on only a small "
    "fraction of frames, while bile, bubbles, food debris, folds and light reflections appear on most of them. "
    "List a finding only when its defining features are clearly seen on the mucosa itself."
)
LOOKALIKES = [
    "yellow, green, orange or brown fluid or staining is bile - not hematin and not blood",
    "bubbles or foam (round shiny outlines, clustered), whatever their colour - not ulcer, erosion or lymphangiectasia",
    "white, yellow or brown particles, flakes or strands lying on or floating over the mucosa are food residue or "
    "debris - not ulcer, erosion, lymphangiectasia, polyp or foreign body",
    "folds, ridges, the bowel wall seen close up, or a fold seen end-on - not polyp or mass",
    "white specular light reflections - not erosion or lymphangiectasia",
    "the pink-to-red colour of normal mucosa, or redness from the capsule being close to the wall - not erythema",
    "normal villi (velvety, uniform) - not lymphangiectasia and not celiac",
    "dark frames, blur or a lumen out of view - not any finding",
]
VIEW_VALUES = ["clear", "partly_obscured", "obscured"]


def instruction_v2() -> str:
    defs = "\n".join(f"- {k}: {d}" for k, (_, d) in FINDINGS.items())
    looks = "\n".join(f"- {x}" for x in LOOKALIKES)
    return (
        "Answer four fields, in this order.\n"
        "1. view: how well the mucosa can be assessed: clear, partly_obscured, or obscured (bubbles, bile, debris, "
        "darkness or blur cover most of it).\n"
        "2. visible_evidence: one short sentence on what is actually visible (mucosa and villi, folds, fluid and its "
        "colour, bubbles, debris, and any lesion with its colour, shape and size).\n"
        f"3. section: the part of the gastrointestinal tract this frame shows ({', '.join(SECTION_VALUES)}).\n"
        "4. findings: every finding from the list below whose defining features are clearly visible on the mucosa "
        "in this frame, each with your confidence between 0 and 1. A frame can have several findings. "
        "If none is clearly visible, return an empty list - this is the correct answer for most frames.\n"
        f"Reportable findings:\n{defs}\n"
        f"Common look-alikes that are NOT findings:\n{looks}"
    )


def schema_v2() -> dict:
    sch = schema()
    props = {"view": {"type": "string", "enum": VIEW_VALUES},
             "visible_evidence": {"type": "string"},
             **sch["properties"]}
    return {**sch, "properties": props, "required": ["view", "visible_evidence", "section", "findings"]}


def load_examples(path: Path | None) -> list:
    """Reference frames for the few-shot prefix: JSON list of {jpeg, answer}; answer follows schema_v2."""
    if not path:
        return []
    return [("Read this frame.", [Path(e["jpeg"]).read_bytes()], json.dumps(e["answer"]))
            for e in json.loads(Path(path).read_text())]


# ── names only (user request): v1 without the one-line definitions, explicit VCE context ─────────
SYSTEM_NAMES = (
    "You are a gastroenterologist reading video capsule endoscopy (VCE) images: single frames taken by a "
    "swallowed capsule camera as it travels from the mouth to the colon. For each frame you record which "
    "section of the gastrointestinal tract it shows and which reportable findings are visible. "
    "Report only what is visible in this frame."
)


def instruction_names() -> str:
    return (
        "1. section: the part of the gastrointestinal tract this frame shows "
        f"({', '.join(SECTION_VALUES)}).\n"
        "2. findings: list every finding from the list below that is clearly visible in this frame, "
        "each with your confidence between 0 and 1. A frame can have several findings. "
        "If none is visible, return an empty list.\n"
        f"Reportable findings: {', '.join(FINDINGS)}.\n"
        "Not findings - never list them: bubbles, mucus, bile, food residue, faecal material, debris, "
        "light reflections, blur, normal folds or villi."
    )


# ── report schema (user request): strict JSON with the fields a VCE report records per frame ────
OBSCURED_BY = ["bubbles", "bile", "food_residue", "faecal_material", "darkness", "blur"]
LANDMARKS = ["none", "z_line", "pylorus", "duodenal_papilla", "ileocecal_valve"]
CUES = ["villi_visible", "gastric_rugae", "colonic_haustra", "faecal_content", "squamous_esophageal_lining"]
SYSTEM_REPORT = (
    "You are a gastroenterologist reading video capsule endoscopy (VCE) images: single frames taken by a "
    "swallowed capsule camera as it travels from the mouth to the colon. For each frame return strict JSON "
    "with the fields a capsule endoscopy report records: image quality, anatomical cues and section, "
    "landmarks, and every reportable finding with its attributes. Report only what is visible in this frame."
)


def instruction_report() -> str:
    defs = "\n".join(f"- {k}: {d}" for k, (_, d) in FINDINGS.items())
    return (
        "Fill every field.\n"
        "- view: clear, partly_obscured or obscured; obscured_by: what covers the mucosa (empty if nothing).\n"
        "- anatomy_cues: true/false for each cue actually visible (villi = small intestine; gastric rugae = "
        "stomach; haustra or faecal content = colon; pale squamous lining = oesophagus).\n"
        f"- section: {', '.join(SECTION_VALUES)}; landmark: {', '.join(LANDMARKS)}.\n"
        "- mucosa: normal or abnormal.\n"
        "- findings: every finding from the list below that is clearly visible, with confidence 0-1, size, "
        "number and bleeding status. Empty list if the mucosa is normal.\n"
        f"Reportable findings:\n{defs}\n"
        "Not findings - never list them: bubbles, mucus, bile, food residue, faecal material, debris, "
        "light reflections, blur, normal folds or villi."
    )


def schema_report() -> dict:
    s_enum = lambda vals: {"type": "string", "enum": list(vals)}  # noqa: E731
    finding = {"type": "object", "additionalProperties": False,
               "properties": {"finding": s_enum(FINDINGS), "confidence": {"type": "number"},
                              "size": s_enum(["under_5mm", "5_to_10mm", "over_10mm", "unknown"]),
                              "number": s_enum(["single", "multiple"]),
                              "bleeding": s_enum(["none", "active", "recent_stigmata"])},
               "required": ["finding", "confidence", "size", "number", "bleeding"]}
    cues = {"type": "object", "additionalProperties": False,
            "properties": {c: {"type": "boolean"} for c in CUES}, "required": list(CUES)}
    props = {"view": s_enum(VIEW_VALUES), "obscured_by": {"type": "array", "items": s_enum(OBSCURED_BY)},
             "anatomy_cues": cues, "section": s_enum(SECTION_VALUES), "landmark": s_enum(LANDMARKS),
             "mucosa": s_enum(["normal", "abnormal"]), "findings": {"type": "array", "items": finding}}
    return {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}


def prompt_parts(version: str) -> tuple[str, str, dict, int]:
    """system, per-frame user text, schema, max tokens."""
    if version == "v1":
        return SYSTEM, instruction(), schema(), 400
    if version == "names":
        return SYSTEM_NAMES, instruction_names(), schema(), 400
    if version == "v2":  # instruction lives in the system message so it is part of the cached prefix
        return SYSTEM_V2 + "\n\n" + instruction_v2(), "Read this frame.", schema_v2(), 500
    if version == "report":
        return SYSTEM_REPORT + "\n\n" + instruction_report(), "Read this frame.", schema_report(), 600
    raise ValueError(version)


def requests(kept_frames: list[dict], version: str = "v1", examples: list | None = None) -> list[Request]:
    system, text, sch, max_tokens = prompt_parts(version)
    return [Request(f"gml-{f['order']}", system, text, [Path(f["jpeg"]).read_bytes()], sch, "galar_frame_read",
                    max_tokens, examples or None)
            for f in kept_frames]


# ── token-probability read-outs ─────────────────────────────────────────────
def _target_dist(logprobs: list, marker: str) -> dict[str, float] | None:
    """{continuation text: prob} over the alternatives at the character right after the first `marker`."""
    text, starts = "", []
    for tok, _, _ in logprobs:
        starts.append(len(text))
        text += tok
    pos = text.find(marker)
    if pos < 0:
        return None
    target = pos + len(marker)
    for i, (tok, lp, alts) in enumerate(logprobs):
        if starts[i] <= target < starts[i] + len(tok):
            off = target - starts[i]
            dist: dict[str, float] = {}
            for a_tok, a_lp in (alts or [[tok, lp]]):
                if len(a_tok) > off and a_tok[:off] == tok[:off]:
                    dist[a_tok[off:]] = dist.get(a_tok[off:], 0.0) + math.exp(a_lp)
            return dist
    return None


def p_any_finding(logprobs: list | None) -> float | None:
    """P(findings list is non-empty), from the token right after '"findings":['."""
    dist = _target_dist(logprobs, '"findings":[') if logprobs else None
    if not dist:
        return None
    empty = sum(v for k, v in dist.items() if k.lstrip().startswith("]"))
    full = sum(v for k, v in dist.items() if k.lstrip().startswith("{"))
    return full / (empty + full) if empty + full > 0 else None


def value_probs(logprobs: list | None, key: str, values: list[str]) -> dict[str, float] | None:
    """P(enum value) for the first occurrence of string field `key`; ambiguous token prefixes split evenly."""
    dist = _target_dist(logprobs, f'"{key}":"') if logprobs else None
    if not dist:
        return None
    out = {v: 0.0 for v in values}
    for cont, pr in dist.items():
        match = [v for v in values if v.startswith(cont) or cont.startswith(v)]
        for v in match:
            out[v] += pr / len(match)
    tot = sum(out.values())
    return {k: v / tot for k, v in out.items()} if tot else None


def apply(kept_frames: list[dict], answers: dict) -> tuple[list[dict], dict]:
    out, failed = [], 0
    for f in kept_frames:
        res = answers[f"gml-{f['order']}"]
        rec = {"order": f["order"], "row": f["row"], "galar_frame": f["galar_frame"], "jpeg": f["jpeg"]}
        if not res.ok:
            rec.update(status="failed", error=res.error)
            failed += 1
        else:
            best: dict[str, float] = {}
            for item in res.data["findings"]:  # de-duplicate, keep max confidence
                lbl = VALUE_TO_LABEL[item["finding"]]
                best[lbl] = max(best.get(lbl, 0.0), float(item["confidence"]))
            rec.update(status="success", section=SECTION_VALUES[res.data["section"]],
                       findings=[{"label": k, "confidence": v} for k, v in sorted(best.items())])
            for k in ("view", "visible_evidence", "obscured_by", "anatomy_cues", "landmark", "mucosa"):
                if k in res.data:
                    rec[k] = res.data[k]
            if res.logprobs:
                rec["p_any"] = p_any_finding(res.logprobs)
                sp = value_probs(res.logprobs, "section", list(SECTION_VALUES))
                rec["section_probs"] = {SECTION_VALUES[k]: v for k, v in sp.items()} if sp else None
                lp = value_probs(res.logprobs, "finding", list(FINDINGS))
                rec["first_label_probs"] = {VALUE_TO_LABEL[k]: v for k, v in lp.items() if v > 0} if lp else None
        out.append(rec)
    return out, {"read": len(out) - failed, "failed": failed}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-run", required=True, help="run whose preprocessed (kept) frames are read")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--model", default="gpt-4.1-mini")
    ap.add_argument("--backend", choices=["batch", "online"], default="online")
    ap.add_argument("--limit", type=int, default=None, help="dev only: first N kept frames")
    ap.add_argument("--prompt", choices=["v1", "names", "v2", "report"], default="v1")
    ap.add_argument("--examples", type=Path, default=None, help="few-shot reference frames JSON (prompt v2)")
    ap.add_argument("--logprobs", type=int, default=0, help="top_logprobs per output token (0 = off)")
    a = ap.parse_args()
    load_dotenv(config.PROJECT_ROOT / ".env")
    src = config.OUTPUT_DIR / "runs" / a.source_run
    name = a.run_name or a.source_run.replace("_galar_", "_galarml_")
    run_dir = config.OUTPUT_DIR / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(run_dir, "run")
    prof = Profiler()

    src_state = json.loads((src / "run_state.json").read_text())
    frames = json.loads((src / "frames.json").read_text())
    kept = [f for f in frames if not f["is_blurry"] and not f["is_redundant"]][: a.limit]
    log.info("%s: %d kept frames from %s", name, len(kept), a.source_run)

    pred_path = run_dir / "predictions.json"
    if pred_path.exists():
        log.info("predictions exist, skipping model calls")
    else:
        backend = make_backend(a.backend, VlmSettings(model=a.model, logprobs=a.logprobs), prof)
        examples = load_examples(a.examples)
        with prof.time("read"):
            answers = backend.run(requests(kept, a.prompt, examples), run_dir, "galar_read")
        preds, info = apply(kept, answers)
        pred_path.write_text(json.dumps(preds, indent=0))
        state = {"config": {**src_state["config"], "source_run": a.source_run, "model": a.model,
                            "backend": a.backend, "approach": "1b galar multi-finding frame read",
                            "prompt": a.prompt, "examples": str(a.examples) if a.examples else None,
                            "n_examples": len(examples), "logprobs": a.logprobs,
                            "system": prompt_parts(a.prompt)[0], "instruction": prompt_parts(a.prompt)[1]},
                 "stage_info": {**src_state["stage_info"], "galar_read": info}}
        (run_dir / "run_state.json").write_text(json.dumps(state, indent=1))
        prof.dump(run_dir / "profile.json")
        log.info("done %s; %s", info, prof.summary())


if __name__ == "__main__":
    main()
