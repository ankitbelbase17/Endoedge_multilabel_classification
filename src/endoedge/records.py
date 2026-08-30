"""Reading, repathing and auditing the Endo_edge JSONL splits.

The JSONL rows were written on another user's scratch. `load_split` rewrites
any stale image root onto the configured root as it reads, so the files on disk
stay untouched and nothing has to be regenerated.
"""

from __future__ import annotations

import collections
import json
import os
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from . import schema
from .config import DataConfig


@dataclass
class Record:
    """One training example: an image path plus its parsed target."""
    image: str
    source: str
    orig_class: str
    target: Dict[str, Any]
    prompt: str
    answer: str
    patient: Optional[str] = None
    index: int = -1

    @property
    def group(self) -> str:
        return schema.key_combined(self.target)

    def as_dict(self) -> Dict[str, Any]:
        return {"image": self.image, "source": self.source,
                "orig_class": self.orig_class, "patient": self.patient,
                "target": self.target}


# ---------------------------------------------------------------------------
# path repair
# ---------------------------------------------------------------------------

def repath(image: str, root: str, stale_roots: Iterable[str]) -> str:
    """Rewrite an image path that points at a stale corpus root."""
    for stale in stale_roots:
        if image.startswith(stale):
            return str(pathlib.Path(root) / image[len(stale):].lstrip("/"))
    return image


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

@dataclass
class LoadReport:
    """What happened while reading a split -- surfaced, never swallowed."""
    split: str
    path: str
    rows_read: int = 0
    repathed: int = 0
    missing_images: List[str] = field(default_factory=list)
    schema_problems: List[Tuple[str, List[str]]] = field(default_factory=list)
    dropped_source: int = 0
    kept: int = 0

    def summary(self) -> str:
        return (f"{self.split}: read {self.rows_read}, kept {self.kept}, "
                f"repathed {self.repathed}, missing {len(self.missing_images)}, "
                f"schema problems {len(self.schema_problems)}, "
                f"filtered by source {self.dropped_source}")


def iter_jsonl(path: os.PathLike | str) -> Iterator[Dict[str, Any]]:
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_split(split: str, cfg: DataConfig) -> Tuple[List[Record], LoadReport]:
    """Read one split into Records, repathing and auditing as it goes."""
    path = cfg.path_for(split)
    report = LoadReport(split=split, path=str(path))
    if not path.exists():
        raise FileNotFoundError(f"split {split!r} not found at {path}")

    keep_sources = set(cfg.sources) if cfg.sources else None
    records: List[Record] = []

    for row in iter_jsonl(path):
        report.rows_read += 1
        if cfg.max_records and len(records) >= cfg.max_records:
            break

        source = row.get("source", "unknown")
        if keep_sources is not None and source not in keep_sources:
            report.dropped_source += 1
            continue

        image = row["image"]
        fixed = repath(image, cfg.root, cfg.stale_roots)
        if fixed != image:
            report.repathed += 1
        image = fixed

        user_msg, assistant_msg = row["messages"][0], row["messages"][1]
        # The builder wrote the prompt as "<image>\n<instruction>". The literal
        # marker is a placeholder for a text-only format; Qwen3-VL carries the
        # image in the message content instead, so it is stripped here and the
        # image is attached structurally in prompts.build_messages.
        prompt = user_msg["content"]
        if prompt.startswith("<image>"):
            prompt = prompt[len("<image>"):].lstrip("\n")

        target = schema.parse_assistant(assistant_msg["content"])
        if cfg.fold_rare_findings:
            target = schema.residual_map(target)

        problems = schema.validate(target)
        if problems:
            report.schema_problems.append((image, problems))

        if cfg.check_images_exist and not os.path.exists(image):
            report.missing_images.append(image)
            if cfg.drop_missing_images:
                continue

        records.append(Record(
            image=image,
            source=source,
            orig_class=row.get("orig_class", ""),
            target=target,
            prompt=prompt,
            answer=schema.to_json(target),
            patient=row.get("patient"),
            index=len(records),
        ))

    report.kept = len(records)
    return records, report


def load_all(cfg: DataConfig, splits: Optional[Iterable[str]] = None
             ) -> Tuple[Dict[str, List[Record]], Dict[str, LoadReport]]:
    out, reports = {}, {}
    for split in (splits or cfg.splits.keys()):
        out[split], reports[split] = load_split(split, cfg)
    return out, reports


# ---------------------------------------------------------------------------
# auditing
# ---------------------------------------------------------------------------

def distribution(records: Iterable[Record],
                 key: str | Callable[[Dict[str, Any]], str] = "combined"
                 ) -> collections.Counter:
    fn = schema.GROUP_KEYS[key] if isinstance(key, str) else key
    return collections.Counter(fn(r.target) for r in records)


def cross_tab(records: Iterable[Record], row_key: str, col_key: str
              ) -> Dict[str, collections.Counter]:
    rf, cf = schema.GROUP_KEYS[row_key], schema.GROUP_KEYS[col_key]
    out: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for r in records:
        out[rf(r.target)][cf(r.target)] += 1
    return dict(out)


def source_counts(records: Iterable[Record]) -> collections.Counter:
    return collections.Counter(r.source for r in records)


def patient_overlap(splits: Dict[str, List[Record]]) -> Dict[Tuple[str, str], int]:
    """Patient ids shared between splits. Must be empty for LIMUC."""
    pats = {name: {r.patient for r in recs if r.patient}
            for name, recs in splits.items()}
    names = sorted(pats)
    return {(a, b): len(pats[a] & pats[b])
            for i, a in enumerate(names) for b in names[i + 1:]}


def image_overlap(splits: Dict[str, List[Record]]) -> Dict[Tuple[str, str], int]:
    """Identical image paths shared between splits. Must be empty."""
    imgs = {name: {r.image for r in recs} for name, recs in splits.items()}
    names = sorted(imgs)
    return {(a, b): len(imgs[a] & imgs[b])
            for i, a in enumerate(names) for b in names[i + 1:]}
