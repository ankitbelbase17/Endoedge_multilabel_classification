"""Post-processing of per-frame Galar reads (experiments, 2026-11-19).

Applied to a galar_ml run's predictions before scoring, so every variant is scored by the same
`galar_ml_metrics` code. A `post` config is a dict; missing keys mean "off":

  anatomy      "raw" (default) | "monotone" | "window" | "window+monotone":
               monotone = best non-decreasing section sequence (mouth -> esophagus -> stomach ->
               small intestine -> colon) fitted to the per-frame answers (token probabilities when
               the run has them, else 0/1 mismatch cost); window = centred sliding-window majority
               over `anatomy_window` kept frames (default 15).
  anatomy_source  name of an anatomy_window run: use its windowed-call sections instead of the
               per-frame answers (then `anatomy` smoothing is applied on top).
  p_any_min    drop all findings on a frame whose P(findings non-empty) is below this value.
  conf_min     drop a finding whose self-reported confidence is below this value.
  drop_view    list of view values (prompt v2) on which findings are dropped, e.g. ["obscured"].
  verifier     name of a verify run (pipeline.verify): keep only findings it confirmed, with its label.
  section_plausible  drop findings that cannot occur in the frame's (post-processed) section (PLAUSIBLE).
  anatomy "colour_cp"  label-free pylorus from colour/texture change point (pipeline.anatomy_colour).

Thresholds are chosen on the DEV video only and then frozen for the test video.
"""

from __future__ import annotations

import copy
import json
import math

from galar_bench import config

ORDER = ["mouth", "esophagus", "stomach", "small intestine", "colon"]
#: where a finding can occur (general GI pathology, not fitted to data); unlisted findings: anywhere
PLAUSIBLE = {
    "esophagitis": ["esophagus"],
    "varices": ["esophagus", "stomach"],
    "celiac": ["small intestine"],
    "lymphangioectasis": ["small intestine"],
    "IBD": ["small intestine", "colon"],
}


def monotone_sections(secs: list[str], probs: list[dict | None] | None = None, eps: float = 1e-3) -> list[str]:
    """Viterbi over a left-to-right chain: each frame either stays in its section or moves forward."""
    n, k = len(secs), len(ORDER)
    if n == 0:
        return []

    def cost(i: int, s: int) -> float:
        p = probs[i] if probs else None
        if p:
            return -math.log(max(p.get(ORDER[s], 0.0), eps))
        return 0.0 if secs[i] == ORDER[s] else 1.0

    inf = float("inf")
    dp = [[inf] * k for _ in range(n)]
    back = [[0] * k for _ in range(n)]
    for s in range(k):
        dp[0][s] = cost(0, s)
    for i in range(1, n):
        best, arg = inf, 0
        for s in range(k):  # running min over previous states <= s
            if dp[i - 1][s] < best:
                best, arg = dp[i - 1][s], s
            dp[i][s] = best + cost(i, s)
            back[i][s] = arg
    s = min(range(k), key=lambda x: dp[n - 1][x])
    out = [0] * n
    for i in range(n - 1, -1, -1):
        out[i] = s
        s = back[i][s]
    return [ORDER[x] for x in out]


CUE_SECTION = [("faecal_content", "colon"), ("colonic_haustra", "colon"), ("villi_visible", "small intestine"),
               ("gastric_rugae", "stomach"), ("squamous_esophageal_lining", "esophagus")]


def section_from_cues(cues: dict | None, fallback: str) -> str:
    """Section implied by the visible cues; the model's own section if it is among them or no cue is set."""
    implied = [sec for cue, sec in CUE_SECTION if cues and cues.get(cue)]
    if not implied:
        return fallback
    return fallback if fallback in implied else implied[0]


def window_majority(secs: list[str], k: int) -> list[str]:
    """Centred sliding-window majority vote (ties -> the frame's own answer)."""
    from collections import Counter
    h = k // 2
    out = []
    for i in range(len(secs)):
        c = Counter(secs[max(0, i - h): i + h + 1]).most_common()
        top = [s for s, n in c if n == c[0][1]]
        out.append(secs[i] if secs[i] in top else top[0])
    return out


def _verifier(name: str) -> dict[int, dict]:
    path = config.OUTPUT_DIR / "runs" / name / "verdicts.json"
    return {v["order"]: v for v in json.loads(path.read_text())}


def apply(preds: dict[int, dict], post: dict | None) -> dict[int, dict]:
    """Return a modified deep copy of {order: prediction}."""
    if not post:
        return preds
    out = copy.deepcopy(preds)
    ok = [o for o in sorted(out) if out[o]["status"] == "success"]

    if post.get("anatomy_source"):
        src = json.loads((config.OUTPUT_DIR / "runs" / post["anatomy_source"] / "anatomy.json").read_text())
        src = {int(k): v for k, v in src.items()}
        for o in ok:
            if o in src:
                out[o]["section_raw"] = out[o]["section"]
                out[o]["section"] = src[o]["section"]
                out[o]["section_probs"] = src[o]["probs"]
    mode = post.get("anatomy") or "raw"
    secs = [out[o]["section"] for o in ok]
    if mode == "colour_cp":  # label-free pylorus from colour/texture (pipeline.anatomy_colour)
        from galar_bench.pipeline.anatomy_colour import sections as colour_sections
        secs, _ = colour_sections([out[o]["jpeg"] for o in ok], secs)
    if "cues" in mode:  # report prompt: derive the section from the visible anatomical cues
        secs = [section_from_cues(out[o].get("anatomy_cues"), s) for o, s in zip(ok, secs, strict=True)]
    if "window" in mode:
        secs = window_majority(secs, int(post.get("anatomy_window", 15)))
    if "monotone" in mode:
        use_p = mode == "monotone" and all(out[o].get("section_probs") for o in ok)
        secs = monotone_sections(secs, [out[o]["section_probs"] for o in ok] if use_p else None)
    if mode != "raw":
        for o, s in zip(ok, secs, strict=True):
            out[o].setdefault("section_raw", out[o]["section"])
            out[o]["section"] = s

    verdicts = _verifier(post["verifier"]) if post.get("verifier") else None
    for o in ok:
        p = out[o]
        f = p["findings"]
        if post.get("p_any_min") is not None and p.get("p_any") is not None and p["p_any"] < post["p_any_min"]:
            f = []
        if post.get("conf_min") is not None:
            f = [d for d in f if d["confidence"] >= post["conf_min"]]
        if post.get("drop_view") and p.get("view") in post["drop_view"]:
            f = []
        if verdicts is not None and f:
            v = verdicts.get(o)
            f = [{"label": lbl, "confidence": 1.0} for lbl in (v["confirmed"] if v else [])]
        if post.get("section_plausible"):  # clinical constraint, applied on the (post-processed) section
            f = [d for d in f if p["section"] in PLAUSIBLE.get(d["label"], ORDER)]
        p["findings"] = f
    return out
