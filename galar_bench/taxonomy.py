"""Label groups and every mapping decision used by ground truth and evaluation.

All mapping choices live here so the PDF, the GT builder and the evaluator
read one source. Each mapping carries a rationale string that is printed in
the dataset report; change a decision here and every number follows.
"""

from __future__ import annotations

SECTIONS = ["mouth", "esophagus", "stomach", "small intestine", "colon"]
LANDMARKS = ["z-line", "pylorus", "ampulla of vater", "ileocecal valve"]
TECHNICAL_VIEW = ["good view", "reduced view", "no view"]  # multi-class, 6 videos only
TECHNICAL_ARTIFACT = ["bubbles", "dirt"]  # multi-label, 6 videos only
PATHOLOGIES = [
    "ulcer",
    "polyp",
    "active bleeding",
    "blood",
    "erythema",
    "erosion",
    "angiectasia",
    "IBD",
    "foreign body",
    "esophagitis",
    "varices",
    "hematin",
    "celiac",
    "cancer",
    "lymphangioectasis",
]
QUALITY_VIDEOS = {5, 8, 9, 13, 14, 22}

# ── Saurin bleeding-potential classification ─────────────────────────────────
# Saurin et al., Endoscopy 2003: P0 no bleeding potential, P1 uncertain
# (red spots, small isolated erosions), P2 high (typical angiectasia, large
# ulceration, tumour, varices). Galar gives no lesion size, so size-dependent
# classes are assigned to the tier the benchmarking guide uses. Blood signs
# (blood / active bleeding / hematin) are not Saurin lesions; the guide counts
# active blood as P2, so they are P2 here but tagged ``bleeding_sign`` so
# "P2 lesions only" can be reported without them.
SAURIN: dict[str, tuple[str, str]] = {
    "lymphangioectasis": ("P0", "No bleeding potential (Saurin P0; guide example)."),
    "celiac": ("P0", "Villous atrophy/scalloping, no bleeding potential. 0 positives in Galar."),
    "foreign body": ("P0", "No bleeding potential; clinically relevant for retention, not bleeding."),
    "erythema": ("P1", "Red spots / erythema = uncertain potential (Saurin P1; guide example)."),
    "erosion": ("P1", "Small isolated erosions = P1 (Saurin; guide example)."),
    "esophagitis": ("P1", "Mucosal inflammation, uncertain potential. 0 positives in Galar."),
    "IBD": ("P1", "Inflammatory mucosa without size grading; ulcerated IBD lesions carry the ulcer label too."),
    "angiectasia": ("P2", "Typical angiectasia is the canonical Saurin P2 lesion."),
    "ulcer": ("P2", "No size in Galar; guide assigns large ulcers P2, so ulcers are counted P2 (upper bound)."),
    "polyp": ("P2", "Guide groups tumours/polyps as P2 (malignant potential)."),
    "cancer": ("P2", "Tumour/mass = P2."),
    "varices": ("P2", "Varices = P2. 0 positives in Galar."),
    "active bleeding": ("P2", "Bleeding sign; guide lists active blood as P2."),
    "blood": ("P2", "Bleeding sign (luminal blood); treated as P2 with the bleeding-sign tag."),
    "hematin": ("P2", "Bleeding sign (digested blood) - marks a recent bleed; P2 with the bleeding-sign tag."),
}
BLEEDING_SIGNS = {"active bleeding", "blood", "hematin"}


def saurin(label: str) -> str:
    return SAURIN[label][0]


# ── Mapping to the endostudio repo vocabulary (FindingType / GISegment) ─────
REPO_FINDING_TYPE: dict[str, str] = {
    "ulcer": "ulcer",
    "polyp": "polyp",
    "active bleeding": "bleeding",
    "blood": "bleeding",
    "hematin": "bleeding",
    "erythema": "erythema",
    "erosion": "erosion",
    "angiectasia": "other",
    "IBD": "other",
    "foreign body": "other",
    "esophagitis": "other",
    "varices": "varix",
    "celiac": "other",
    "cancer": "mass",
    "lymphangioectasis": "other",
}

#: Galar section -> repo GISegment values it covers (capsule LANDMARKS_FOR list).
REPO_SEGMENTS: dict[str, list[str]] = {
    "mouth": ["oropharynx"],  # NOTE: oropharynx is NOT in LANDMARKS_FOR[CAPSULE]
    "esophagus": ["esophagus"],
    "stomach": ["stomach"],
    "small intestine": ["duodenum", "jejunum", "ileum"],
    "colon": ["cecum", "ascending_colon", "transverse_colon", "descending_colon", "sigmoid_colon", "rectum"],
}

# ── Reachability by the fine-tuned Endoedge Qwen3-VL-8B ──────────────────────
# Whether a Galar label has a counterpart among the 54 source classes of
# LIMUC (4) + GastroVision (27) + HyperKvasir (23), per their public class
# lists. "partial" = related class, different organ or definition.
# TO VERIFY against the Endoedge canonical schema mapping before final runs.
FINETUNE_REACH: dict[str, tuple[str, str]] = {
    "polyp": ("yes", "HK polyps; GV colon polyps, gastric polyps"),
    "ulcer": ("yes", "GV ulcer"),
    "angiectasia": ("yes", "GV angiectasia"),
    "blood": ("yes", "GV blood in lumen"),
    "active bleeding": ("partial", "only GV blood in lumen (no active-bleeding class)"),
    "hematin": ("no", "no digested-blood class"),
    "erythema": ("yes", "GV erythema"),
    "erosion": ("no", "no erosion class"),
    "IBD": ("partial", "LIMUC/HK ulcerative colitis, GV mucosal inflammation large bowel (colon only)"),
    "cancer": ("partial", "GV colorectal cancer (colon only)"),
    "varices": ("yes", "GV esophageal varices"),
    "esophagitis": ("yes", "HK esophagitis a / b-d, GV esophagitis"),
    "foreign body": ("no", "GV accessory tools is instruments, not foreign bodies"),
    "lymphangioectasis": ("no", "no counterpart"),
    "celiac": ("no", "no counterpart"),
    "z-line": ("yes", "HK z-line, GV GE-junction normal z-line"),
    "pylorus": ("yes", "HK/GV pylorus"),
    "ileocecal valve": ("yes", "GV ileocecal valve"),
    "ampulla of vater": ("no", "no counterpart (GV duodenal bulb is nearby anatomy only)"),
    "mouth": ("no", "no oral-cavity class"),
    "esophagus": ("yes", "GV normal esophagus"),
    "stomach": ("yes", "GV normal stomach, HK retroflex-stomach"),
    "small intestine": ("partial", "GV duodenal bulb, small bowel terminal ileum; HK ileum"),
    "colon": ("yes", "cecum, retroflex rectum, large-bowel mucosa classes"),
}
