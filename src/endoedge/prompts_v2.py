"""System-prompt bank and paired/unpaired instruction construction.

Two conditions are mixed inside every batch:

  unpaired  the system prompt establishes the expert role only. The model must
            decide on its own which of the nine keys the image supports.
  paired    the sampled system prompt is EXTENDED with an explicit request for
            exactly the keys this sample's annotation establishes, read from
            reports/schema_key_presence.csv.

The paired condition is teacher-forcing the field selection so the model can
learn the field semantics; the unpaired condition is what inference looks like.
Mixing them ~50/50 per batch means every optimiser step sees both.

The role prompt is sampled per batch (one draw shared by the batch), the
paired/unpaired decision is drawn per sample, so the 50/50 is approximate by
construction -- a Bernoulli draw, not a hard quota.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional, Sequence

# --- 25 role prompts, same meaning, different surface form -----------------
SYSTEM_PROMPTS: List[str] = [
    "You are a gastrointestinal endoscopy expert. Analyse the endoscopic image and report your findings as JSON.",
    "You are an expert gastroenterologist reading GI endoscopy and colonoscopy images. Report what you observe as JSON.",
    "Act as a consultant gastroenterologist interpreting an endoscopic still frame. Return your assessment in JSON.",
    "You are a senior endoscopist. Examine the image from a GI endoscopy or colonoscopy and describe it as structured JSON.",
    "You are a clinical expert in gastrointestinal endoscopy. Read the image and produce a structured JSON report.",
    "As a specialist in digestive endoscopy, review this frame and summarise your findings in JSON form.",
    "You are a board-certified gastroenterologist. Interpret the endoscopic image and answer with JSON only.",
    "You are an experienced GI endoscopist reviewing a captured frame. Provide a structured JSON report.",
    "Take the role of a gastrointestinal imaging specialist. Assess the endoscopy image and reply in JSON.",
    "You are a physician trained in upper and lower GI endoscopy. Report the contents of this image as JSON.",
    "You are an endoscopy reporting assistant with expert gastroenterology knowledge. Output JSON describing the frame.",
    "As an expert reader of colonoscopy and gastroscopy images, characterise this frame and return JSON.",
    "You are a gastroenterology specialist performing image review. Summarise the endoscopic frame as JSON.",
    "You are an expert in luminal GI endoscopy. Evaluate the image and respond with a structured JSON report.",
    "Assume the role of an endoscopy consultant. Read this GI image and give a JSON description of the findings.",
    "You are a digestive-tract endoscopy expert. Report the anatomy and pathology in this frame as JSON.",
    "You are a clinical gastroenterologist annotating endoscopic images. Reply with a JSON report of this frame.",
    "As a GI endoscopy reading specialist, interpret this image and express your findings in JSON.",
    "You are an expert reviewer of endoscopic video stills from the gastrointestinal tract. Answer in JSON.",
    "You are a gastroenterology attending interpreting an endoscopy capture. Provide the findings as JSON.",
    "You are a specialist in endoscopic diagnosis of gastrointestinal disease. Describe this image in JSON.",
    "Serve as an expert endoscopy image reader. Assess the gastrointestinal frame and reply with JSON.",
    "You are a trained GI endoscopist reporting on a still image. Produce a structured JSON assessment.",
    "You are an expert in gastroscopy and colonoscopy interpretation. Report this frame's contents as JSON.",
    "You are a gastrointestinal endoscopy diagnostician. Examine the image and return your report as JSON.",
]
assert len(SYSTEM_PROMPTS) == 25, len(SYSTEM_PROMPTS)

# Human-readable gloss for each schema key, used to build the paired ask.
KEY_ASK: Dict[str, str] = {
    "abnormality_present": "whether a pathological abnormality is present (`abnormality_present`)",
    "abnormality_type":    "the type of abnormality (`abnormality_type`)",
    "grade":               "the severity grade of the finding (`grade`)",
    "instrument_present":  "whether an accessory instrument is visible (`instrument_present`)",
    "landmark":            "the anatomical landmark shown (`landmark`)",
    "landmark_certain":    "whether the anatomy is established by the image (`landmark_certain`)",
    "prep_quality":        "the bowel preparation / mucosal view quality (`prep_quality`)",
    "procedure":           "the therapeutic procedure shown (`procedure`)",
    "tract":               "which GI tract the image is from (`tract`)",
}

SCHEMA_KEYS_V2 = ("abnormality_present", "abnormality_type", "grade",
                  "instrument_present", "landmark", "landmark_certain",
                  "prep_quality", "procedure", "tract")

# The task instruction that goes in the user turn, alongside the image. Fixed
# across both conditions so the only difference between paired and unpaired is
# the system turn.
USER_INSTRUCTION = (
    "Report the findings in this GI endoscopy image as JSON. The available "
    "fields are: " + ", ".join(SCHEMA_KEYS_V2) + ". Include ONLY the fields "
    "the image establishes; omit any field you cannot determine."
)


def paired_suffix(present_keys: Sequence[str]) -> str:
    """The explicit ask appended to the role prompt in the paired condition."""
    asks = [KEY_ASK[k] for k in SCHEMA_KEYS_V2 if k in set(present_keys)]
    if not asks:
        return (" For this image none of the report fields can be established; "
                "return an empty JSON object.")
    if len(asks) == 1:
        body = asks[0]
    else:
        body = ", ".join(asks[:-1]) + ", and " + asks[-1]
    return (f" For this image, report {body}. "
            "Include only those fields and omit all others.")


def build_system(role: str, paired: bool, present_keys: Sequence[str]) -> str:
    return role + (paired_suffix(present_keys) if paired else "")


class PromptSampler:
    """Draws a role prompt per batch and a paired/unpaired flag per sample.

    `seed` makes the whole schedule reproducible; `epoch`/`step` are folded in
    so a resumed run reproduces the same draws it would have made.
    """

    def __init__(self, paired_ratio: float = 0.75, seed: int = 0,
                 prompts: Optional[List[str]] = None):
        if not 0.0 <= paired_ratio <= 1.0:
            raise ValueError(f"paired_ratio must be in [0,1], got {paired_ratio}")
        self.paired_ratio = paired_ratio
        self.seed = seed
        self.prompts = prompts or SYSTEM_PROMPTS

    def role_for_batch(self, step: int) -> str:
        return self.prompts[random.Random((self.seed, step, "role")
                                          .__hash__() & 0xFFFFFFFF)
                            .randrange(len(self.prompts))]

    def paired_for_sample(self, step: int, index: int) -> bool:
        r = random.Random((self.seed, step, index, "pair").__hash__() & 0xFFFFFFFF)
        return r.random() < self.paired_ratio
