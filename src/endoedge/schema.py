"""
Endo_edge target schema.

Every image maps to one JSON object with six keys, always all six present,
`null` wherever the source label does not establish a value:

    landmark             one of 11 canonical anatomical names, or null
    landmark_certain     false when the source does not establish anatomy
    tract                "upper" | "lower" | null
    abnormality_present  true | false | null
    abnormality_type     one of 14 canonical finding names, or null
    grade                severity string where the source provides one, else null

The three corpora are single-label: an image names EITHER a landmark OR a
finding, never both. For a finding image the anatomy is therefore UNKNOWN, not
absent -- encoded as landmark=null with landmark_certain=false. Training those
as "no landmark" would teach the model that a finding implies no anatomy, so
`landmark_certain` is the flag that keeps the two cases apart and any masked
loss over the landmark head must consult it.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

# Key order is fixed and is what gets serialised into the assistant turn.
# It is sorted alphabetically to match what scripts/02_build_jsonl.py emitted,
# so a target parsed out of the JSONL re-serialises byte-identically.
SCHEMA_KEYS: tuple = (
    "abnormality_present",
    "abnormality_type",
    "grade",
    "landmark",
    "landmark_certain",
    "tract",
)

# Eleven-class landmark vocabulary, the in-distribution set used by NCDD and
# NERO on this data. Ordered upper tract first, then lower.
LANDMARKS: tuple = (
    "esophagus",
    "gej_zline",
    "stomach",
    "pylorus",
    "duodenal_bulb",
    "small_bowel_terminal_ileum",
    "cecum",
    "ileocecal_valve",
    "large_bowel_mucosa",
    "retroflex_rectum",
    "colon_diverticula",
)

ABNORMALITY_TYPES: tuple = (
    "ulcerative_colitis",
    "therapeutic",
    "polyp",
    "accessory_tools",
    "esophagitis",
    "barretts",
    "blood_in_lumen",
    "colorectal_cancer",
    "mucosal_inflammation",
    "angiectasia",
    "erythema",
    "esophageal_varices",
    "ulcer",
    "hemorrhoids",
)

TRACTS: tuple = ("upper", "lower")

# Grades actually present in the corpus, by finding type.
GRADES: Dict[str, tuple] = {
    "esophagitis": ("a", "b-d"),
    "barretts": ("short-segment",),
    "ulcerative_colitis": ("0-1", "1", "1-2", "2", "2-3", "3"),
}
ALL_GRADES: tuple = tuple(sorted({g for v in GRADES.values() for g in v}))

# The four rarest findings (<20 images each). Too sparse for a per-class recall
# number to mean anything; `residual_map` folds them into one bucket when the
# caller asks for it. Off by default -- this is an evaluation decision, not a
# data-loading one, so it stays opt-in and explicit.
RARE_TYPES: tuple = ("angiectasia", "erythema", "esophageal_varices", "ulcer",
                     "hemorrhoids")
RESIDUAL_LABEL = "other_finding"

# Landmark -> tract, used to cross-check the tract field.
LANDMARK_TRACT: Dict[str, str] = {
    "esophagus": "upper",
    "gej_zline": "upper",
    "stomach": "upper",
    "pylorus": "upper",
    "duodenal_bulb": "upper",
    "small_bowel_terminal_ileum": "lower",
    "cecum": "lower",
    "ileocecal_valve": "lower",
    "large_bowel_mucosa": "lower",
    "retroflex_rectum": "lower",
    "colon_diverticula": "lower",
}

LANDMARK_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(LANDMARKS)}
TYPE_TO_ID: Dict[str, int] = {n: i for i, n in enumerate(ABNORMALITY_TYPES)}


def empty_target() -> Dict[str, Any]:
    """A target with every key present and nothing asserted."""
    return {
        "landmark": None,
        "landmark_certain": False,
        "tract": None,
        "abnormality_present": None,
        "abnormality_type": None,
        "grade": None,
    }


def canonicalise(target: Dict[str, Any]) -> Dict[str, Any]:
    """Fill in missing keys and normalise string case/whitespace."""
    out = empty_target()
    out.update({k: v for k, v in target.items() if k in out})
    for k in ("landmark", "tract", "abnormality_type", "grade"):
        v = out[k]
        if isinstance(v, str):
            v = v.strip().lower()
            out[k] = v or None
    return out


def to_json(target: Dict[str, Any]) -> str:
    """Serialise exactly as the assistant turn is written in the JSONL."""
    return json.dumps(canonicalise(target), ensure_ascii=False, sort_keys=True)


def validate(target: Dict[str, Any]) -> List[str]:
    """Return a list of schema violations; empty list means the target is clean."""
    problems: List[str] = []
    t = canonicalise(target)

    missing = [k for k in SCHEMA_KEYS if k not in t]
    if missing:
        problems.append(f"missing keys: {missing}")

    if t["landmark"] is not None and t["landmark"] not in LANDMARKS:
        problems.append(f"unknown landmark {t['landmark']!r}")
    # RESIDUAL_LABEL is not one of the fourteen source types; it is what
    # residual_map collapses the sparsest ones into, so it is valid here too.
    if (t["abnormality_type"] is not None
            and t["abnormality_type"] not in ABNORMALITY_TYPES
            and t["abnormality_type"] != RESIDUAL_LABEL):
        problems.append(f"unknown abnormality_type {t['abnormality_type']!r}")
    if t["tract"] is not None and t["tract"] not in TRACTS:
        problems.append(f"unknown tract {t['tract']!r}")
    if not isinstance(t["landmark_certain"], bool):
        problems.append(f"landmark_certain must be bool, got {t['landmark_certain']!r}")
    if t["abnormality_present"] is not None and not isinstance(t["abnormality_present"], bool):
        problems.append(f"abnormality_present must be bool or null, got {t['abnormality_present']!r}")

    # A named landmark must be flagged certain, and an unnamed one must not be.
    if t["landmark"] is not None and not t["landmark_certain"]:
        problems.append("landmark named but landmark_certain is false")
    if t["landmark"] is None and t["landmark_certain"]:
        problems.append("landmark_certain is true but no landmark named")

    # Anatomy implies the tract it lives in.
    if t["landmark"] is not None:
        want = LANDMARK_TRACT[t["landmark"]]
        if t["tract"] not in (None, want):
            problems.append(f"landmark {t['landmark']} is {want} tract, got {t['tract']!r}")

    # A named finding must be flagged present; nothing named must not be.
    if t["abnormality_type"] is not None and t["abnormality_present"] is False:
        problems.append("abnormality_type named but abnormality_present is false")
    if t["abnormality_present"] is True and t["abnormality_type"] is None:
        problems.append("abnormality_present is true but no abnormality_type named")

    # A grade only means something attached to a finding the corpus grades.
    if t["grade"] is not None:
        if t["abnormality_type"] is None:
            problems.append("grade set with no abnormality_type")
        else:
            allowed = GRADES.get(t["abnormality_type"])
            if allowed is None:
                problems.append(f"{t['abnormality_type']} carries no grades in this corpus")
            elif t["grade"] not in allowed:
                problems.append(f"grade {t['grade']!r} not one of {allowed} for "
                                f"{t['abnormality_type']}")
    return problems


def parse_assistant(content: str) -> Dict[str, Any]:
    """Parse the assistant turn of a JSONL row back into a target dict."""
    return canonicalise(json.loads(content))


def residual_map(target: Dict[str, Any]) -> Dict[str, Any]:
    """Fold the four sparsest finding types into a single residual category."""
    t = dict(target)
    if t.get("abnormality_type") in RARE_TYPES:
        t["abnormality_type"] = RESIDUAL_LABEL
        t["grade"] = None
    return t


# ---------------------------------------------------------------------------
# Grouping keys. These drive class-balanced sampling and the per-class report;
# each returns one string per record so counts stay easy to read.
# ---------------------------------------------------------------------------

def key_landmark(target: Dict[str, Any]) -> str:
    if target.get("landmark"):
        return f"landmark:{target['landmark']}"
    return "landmark:unknown" if not target.get("landmark_certain") else "landmark:none"


def key_finding(target: Dict[str, Any]) -> str:
    if target.get("abnormality_type"):
        return f"finding:{target['abnormality_type']}"
    if target.get("abnormality_present") is False:
        return "finding:none"
    return "finding:unknown"


def key_grade(target: Dict[str, Any]) -> str:
    t, g = target.get("abnormality_type"), target.get("grade")
    return f"grade:{t}:{g}" if t and g else "grade:none"


def key_task(target: Dict[str, Any]) -> str:
    """Which of the two supervision signals this image actually carries."""
    if target.get("landmark"):
        return "task:landmark"
    if target.get("abnormality_type"):
        return "task:finding"
    if target.get("abnormality_present") is False:
        return "task:normal"
    return "task:unknown"


def key_combined(target: Dict[str, Any]) -> str:
    """Finding identity where there is one, else landmark identity.

    This is the default balancing key: it is the finest partition that every
    record belongs to exactly once, so weights over it are well defined.
    """
    if target.get("abnormality_type"):
        g = target.get("grade")
        return f"finding:{target['abnormality_type']}" + (f":{g}" if g else "")
    if target.get("landmark"):
        return f"landmark:{target['landmark']}"
    return key_task(target)


GROUP_KEYS = {
    "landmark": key_landmark,
    "finding": key_finding,
    "grade": key_grade,
    "task": key_task,
    "combined": key_combined,
}
