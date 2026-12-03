"""Prompts and schemas: endostudio ``worker/vlm/prompts.py`` VERBATIM, with one change.

The only change (user-approved "Approach 1: Galar vocab, repo wording") is that
the frame-analysis ``finding_type`` enum is a parameter. ``REPO_FINDING_TYPES``
reproduces the repo enum exactly; ``GALAR_FINDING_TYPES`` swaps in Galar's
reportable pathologies. Every instruction string is unchanged.
"""

from __future__ import annotations

#: endostudio_domain.FindingType values, in declaration order.
REPO_FINDING_TYPES = [
    "erythema", "erosion", "ulcer", "polyp", "mass", "varix", "bleeding", "stricture", "diverticulum", "other",
]

#: Galar's 15 pathologies as model-facing enum values (+ "other").
GALAR_FINDING_TYPES = [
    "ulcer", "polyp", "active_bleeding", "blood", "erythema", "erosion", "angiectasia", "inflammation",
    "foreign_body", "esophagitis", "varices", "hematin", "celiac_pattern", "mass", "lymphangiectasia", "other",
]

#: model-facing value -> Galar label (None = no Galar counterpart).
GALAR_VOCAB_TO_LABEL = {
    "ulcer": "ulcer", "polyp": "polyp", "active_bleeding": "active bleeding", "blood": "blood",
    "erythema": "erythema", "erosion": "erosion", "angiectasia": "angiectasia", "inflammation": "IBD",
    "foreign_body": "foreign body", "esophagitis": "esophagitis", "varices": "varices", "hematin": "hematin",
    "celiac_pattern": "celiac", "mass": "cancer", "lymphangiectasia": "lymphangioectasis", "other": None,
}

VOCABS = {"repo": REPO_FINDING_TYPES, "galar": GALAR_FINDING_TYPES}


# ── Temporal segmentation (verbatim) ─────────────────────────────────────────

SEGMENTATION_SYSTEM = (
    "You are a gastroenterologist labelling anatomical landmarks in endoscopy "
    "frames. Answer only with a landmark from the list you are given."
)


def segmentation_instruction(landmarks: list[str]) -> str:
    return (
        "Which anatomical landmark does this frame show?\n"
        f"Choose exactly one of: {', '.join(landmarks)}.\n"
        "Give a confidence between 0 and 1."
    )


def segmentation_schema(landmarks: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "landmark": {"type": "string", "enum": landmarks},
            "confidence": {"type": "number"},
        },
        "required": ["landmark", "confidence"],
        "additionalProperties": False,
    }


# ── Frame analysis (verbatim text; enum parameterised) ───────────────────────

FRAME_ANALYSIS_SYSTEM = (
    "You are a gastroenterologist inspecting a single endoscopy frame for "
    "mucosal abnormality. Report only what is visible in this frame. Do not "
    "speculate about anatomy outside it, and do not diagnose."
)


def frame_analysis_instruction(landmark: str) -> str:
    return (
        f"This frame was taken in the {landmark.replace('_', ' ')}.\n"
        "Is there any visible mucosal abnormality?\n"
        "If there is, give its category, a label of at most six words for a "
        "findings list, one sentence describing it, and your confidence.\n"
        "If nothing abnormal is visible, set has_anomaly false and leave the "
        "label and description empty."
    )


def frame_analysis_schema(finding_types: list[str]) -> dict:
    return {
        "type": "object",
        "properties": {
            "has_anomaly": {"type": "boolean"},
            "finding_type": {"type": "string", "enum": [*finding_types, "none"]},
            "label": {"type": "string"},
            "description": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["has_anomaly", "finding_type", "label", "description", "confidence"],
        "additionalProperties": False,
    }


# ── Report generation (verbatim) ────────────────────────────────────────────

REPORT_SYSTEM = (
    "You are a gastroenterologist drafting the findings section of an endoscopy "
    "report. Write plain clinical prose. Every sentence must rest on at least "
    "one of the numbered observations you are given. Never mention observation "
    "numbers or the word 'observation' in the sentence text — citations are "
    "recorded separately."
)


def report_instruction(landmark: str, observations: list[str]) -> str:
    numbered = "\n".join(f"[{index}] {text}" for index, text in enumerate(observations))
    return (
        f"Observations recorded in the {landmark.replace('_', ' ')}:\n{numbered}\n\n"
        "Write one to three sentences summarising these findings for the report.\n"
        "For each sentence, list its citations. A citation is an observation "
        "number plus a short phrase from your own sentence that the observation "
        "supports.\n"
        "The phrase must appear verbatim in the sentence, must be at most eight "
        "words, and must never be the whole sentence — pick the few words that "
        "name the abnormality itself."
    )


REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "sentences": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "citations": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "observation": {"type": "integer"},
                                "phrase": {"type": "string"},
                            },
                            "required": ["observation", "phrase"],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": ["text", "citations"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["sentences"],
    "additionalProperties": False,
}

# ── Impression and recommendation (verbatim) ────────────────────────────────

SUMMARY_SYSTEM = (
    "You are a gastroenterologist closing an endoscopy report. You are given "
    "the clinical indication and the findings recorded in each anatomical "
    "segment. Write only what those findings support. Do not invent findings, "
    "do not restate every sentence, and do not hedge with phrases like "
    "'further correlation may be required' unless the findings genuinely leave "
    "a question open."
)


def summary_instruction(procedure: str, indication: str, sections: dict[str, list[str]]) -> str:
    recorded = "\n\n".join(
        f"{landmark.replace('_', ' ').title()}:\n" + "\n".join(f"- {line}" for line in lines)
        for landmark, lines in sections.items()
    )
    return (
        f"Procedure: {procedure}\n"
        f"Clinical indication: {indication}\n\n"
        f"Findings:\n{recorded or '- No abnormality was recorded.'}\n\n"
        "Give an impression of one or two sentences: the diagnostic summary, "
        "naming the abnormality and the segment it was seen in, in the terms a "
        "gastroenterologist would use.\n"
        "Then give a recommendation of one short paragraph: what should happen "
        "next — treatment, biopsy or histology if tissue was taken, surveillance "
        "interval, and what would warrant earlier review."
    )


SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "impression": {"type": "string"},
        "recommendation": {"type": "string"},
    },
    "required": ["impression", "recommendation"],
    "additionalProperties": False,
}

NO_FINDINGS_IMPRESSION = "Normal endoscopic examination. No mucosal abnormality was identified."
NO_FINDINGS_RECOMMENDATION = (
    "No endoscopic follow-up is indicated on the basis of this examination. "
    "Manage according to clinical judgement."
)

# ── Repo domain constants (endostudio_domain), copied ────────────────────────

#: GISegment declaration order = anatomical order used to sort report sections.
GI_SEGMENTS = [
    "oropharynx", "esophagus", "ge_junction", "stomach", "pylorus", "duodenum", "jejunum", "ileum", "cecum",
    "ascending_colon", "transverse_colon", "descending_colon", "sigmoid_colon", "rectum",
]
ANATOMICAL_ORDER = {segment: index for index, segment in enumerate(GI_SEGMENTS)}
#: LANDMARKS_FOR[GIProcedures.CAPSULE_ENDOSCOPY]
CAPSULE_LANDMARKS = [
    "esophagus", "stomach", "duodenum", "jejunum", "ileum", "cecum", "ascending_colon", "transverse_colon",
    "descending_colon", "sigmoid_colon", "rectum",
]
CAPSULE_PROCEDURE = "Capsule Endoscopy"
