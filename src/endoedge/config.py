"""Configuration objects for the Endo_edge data pipeline.

Plain dataclasses with a YAML/dict loader on top, so a run is reproducible from
one file and every default is visible in one place.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

DEFAULT_ROOT = os.environ.get(
    "ENDOEDGE_ROOT", "/iopsstor/scratch/cscs/dthapa/EndoEdge")

# The JSONL was written on another user's scratch, which is read-only from
# here. Any path under a known stale root is rewritten onto `root` at load
# time; the files on disk are left untouched.
STALE_ROOTS: tuple = (
    "/iopsstor/scratch/cscs/dbartaula/Endo_edge",
    "/capstor/scratch/cscs/dbartaula/Endo_edge",
)


@dataclass
class DataConfig:
    root: str = DEFAULT_ROOT
    jsonl_dir: Optional[str] = None          # defaults to <root>/jsonl
    splits: Dict[str, str] = field(default_factory=lambda: {
        "train": "train.jsonl", "val": "val.jsonl", "test": "test.jsonl"})

    stale_roots: tuple = STALE_ROOTS
    # Verify every image exists before training. 30k stat() calls on Lustre is
    # a few seconds and it fails loudly here instead of inside epoch 3.
    check_images_exist: bool = True
    drop_missing_images: bool = True

    sources: Optional[List[str]] = None      # None = all of gastrovision/hyperkvasir/limuc
    fold_rare_findings: bool = False         # collapse the 4 sparsest types
    max_records: Optional[int] = None        # debug: truncate each split

    def dir_for_jsonl(self) -> pathlib.Path:
        return pathlib.Path(self.jsonl_dir or (pathlib.Path(self.root) / "jsonl"))

    def path_for(self, split: str) -> pathlib.Path:
        return self.dir_for_jsonl() / self.splits[split]


@dataclass
class ProcessorConfig:
    model_id: str = "Qwen/Qwen3-VL-8B-Instruct"
    # Visual token budget. Qwen3-VL uses patch 16 with merge 2, so one visual
    # token covers a 32x32 pixel block: max_pixels/1024 is the token ceiling.
    # 768*768 -> 576 visual tokens, which keeps the longest sequence near 700
    # while leaving GastroVision's 2Mpx frames legible.
    min_pixels: int = 128 * 128
    max_pixels: int = 768 * 768
    max_length: int = 1024
    # Sequence should never reach max_length once max_pixels is set; if it does
    # the answer would be truncated away, so fail rather than train on garbage.
    on_overflow: str = "error"               # "error" | "warn" | "skip"
    trust_remote_code: bool = False


@dataclass
class LoaderConfig:
    batch_size: int = 4
    eval_batch_size: Optional[int] = None    # defaults to batch_size
    num_workers: int = 8
    pin_memory: bool = True
    prefetch_factor: int = 4
    persistent_workers: bool = True
    drop_last: bool = True                   # train only
    seed: int = 0

    # Long-tail handling. Seven finding types have <200 examples and four have
    # <20, so uniform sampling starves them. alpha interpolates between the
    # natural distribution (0.0) and fully balanced (1.0); 0.5 is inverse-sqrt
    # frequency, which lifts the tail without drowning the head.
    balance: bool = True
    balance_key: str = "combined"            # see schema.GROUP_KEYS
    balance_alpha: float = 0.5
    samples_per_epoch: Optional[int] = None  # defaults to len(dataset)
    replacement: bool = True


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    processor: ProcessorConfig = field(default_factory=ProcessorConfig)
    loader: LoaderConfig = field(default_factory=LoaderConfig)

    log_dir: Optional[str] = None            # defaults to <root>/logs

    def dir_for_logs(self) -> pathlib.Path:
        return pathlib.Path(self.log_dir or (pathlib.Path(self.data.root) / "logs"))

    # -- serialisation ----------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Config":
        d = dict(d or {})
        return cls(
            data=DataConfig(**d.get("data", {})),
            processor=ProcessorConfig(**d.get("processor", {})),
            loader=LoaderConfig(**d.get("loader", {})),
            log_dir=d.get("log_dir"),
        )

    @classmethod
    def from_yaml(cls, path: str | os.PathLike) -> "Config":
        import yaml
        with open(path) as fh:
            return cls.from_dict(yaml.safe_load(fh) or {})

    def apply_overrides(self, overrides: Dict[str, Any]) -> "Config":
        """Apply dotted `section.field=value` overrides from the CLI."""
        for dotted, value in overrides.items():
            if value is None:
                continue
            section, _, field_name = dotted.partition(".")
            target = getattr(self, section, None) if field_name else self
            name = field_name or section
            if target is None or not hasattr(target, name):
                raise KeyError(f"unknown config field {dotted!r}")
            setattr(target, name, value)
        return self
