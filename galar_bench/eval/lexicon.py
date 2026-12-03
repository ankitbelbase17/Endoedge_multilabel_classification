"""Map report free text to Galar reporting categories (deterministic, auditable).

Report language rarely separates luminal blood / active bleeding / hematin, so
they score as one category, "bleeding sign" (all Saurin P2). cancer is scored
as "mass". Every match is returned with its span so the PDF can show why a
sentence was credited. A match is dropped if a negation cue appears earlier in
the same clause.
"""

from __future__ import annotations

import re

#: Galar label -> reporting category.
CATEGORY = {
    "ulcer": "ulcer", "polyp": "polyp", "active bleeding": "bleeding sign", "blood": "bleeding sign",
    "hematin": "bleeding sign", "erythema": "erythema", "erosion": "erosion", "angiectasia": "angiectasia",
    "IBD": "inflammation", "foreign body": "foreign body", "esophagitis": "esophagitis", "varices": "varices",
    "celiac": "celiac", "cancer": "mass", "lymphangioectasis": "lymphangiectasia",
}
CATEGORY_TIER = {"ulcer": "P2", "polyp": "P2", "bleeding sign": "P2", "angiectasia": "P2", "mass": "P2",
                 "varices": "P2", "erythema": "P1", "erosion": "P1", "inflammation": "P1", "esophagitis": "P1",
                 "lymphangiectasia": "P0", "foreign body": "P0", "celiac": "P0"}

PATTERNS = {
    "ulcer": [r"\bulcer", r"\bulcerat"],
    "polyp": [r"\bpolyp", r"\bpolypoid"],
    "bleeding sign": [r"\bblood\b", r"\bbleed", r"\bhaemorrhag", r"\bhemorrhag", r"\bhematin", r"\bhaematin",
                      r"digested blood", r"\bclot"],
    "erythema": [r"\berythem", r"\bredness\b", r"\bhyperaemi", r"\bhyperemi", r"\bred spot"],
    "erosion": [r"\berosion", r"\berosive", r"\baphth"],
    "angiectasia": [r"(?<!lymph)angi[o]?ectas", r"angiodysplas", r"vascular ectasi", r"telangiect", r"\bavm\b",
                    r"vascular malformation", r"vascular lesion"],
    "inflammation": [r"\binflamm", r"\bcrohn", r"\bcolitis\b", r"\bibd\b", r"\benteritis\b"],
    "foreign body": [r"foreign bod", r"\bretained\b", r"\bdebris-like object"],
    "esophagitis": [r"o?esophagitis"],
    "varices": [r"\bvari[cx]", r"\bvarices\b"],
    "celiac": [r"\bc[o]?eliac", r"villous atroph", r"\bscallop"],
    "mass": [r"\bmass\b", r"\btumou?r", r"\bneoplas", r"\bmalignan", r"\bcarcinom", r"\bcancer"],
    "lymphangiectasia": [r"lymphangi", r"white (?:villi|spots)", r"\bchylous", r"dilated lacteal"],
}
NEGATION = re.compile(r"\b(no|not|without|absence of|negative for|free of|nor)\b[^.;:]*$", re.IGNORECASE)
_COMPILED = {cat: [re.compile(p, re.IGNORECASE) for p in pats] for cat, pats in PATTERNS.items()}


def extract(text: str) -> list[dict]:
    """Return [{category, match, start, negated}] for one sentence/paragraph."""
    hits = []
    for cat, pats in _COMPILED.items():
        for pat in pats:
            for m in pat.finditer(text):
                prefix = text[: m.start()]
                clause = re.split(r"[.;:]|\bbut\b|\bwith\b", prefix)[-1]
                hits.append({"category": cat, "match": m.group(0), "start": m.start(),
                             "negated": bool(NEGATION.search(clause))})
    return hits


def categories(text: str) -> set[str]:
    return {h["category"] for h in extract(text) if not h["negated"]}
