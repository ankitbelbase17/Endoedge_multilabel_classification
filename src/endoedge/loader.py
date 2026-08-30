"""Assembling processor, datasets, samplers and DataLoaders."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import records as records_mod
from .collate import InferenceCollator, QwenVLCollator
from .config import Config, LoaderConfig, ProcessorConfig
from .dataset import EndoscopyDataset
from .records import LoadReport, Record
from .sampling import build_sampler


def build_processor(cfg: ProcessorConfig):
    """Load the Qwen3-VL processor with an explicit visual token budget.

    Qwen3-VL uses patch 16 with merge 2, so one visual token covers a 32x32
    block: max_pixels/1024 is the hard ceiling on visual tokens per image.
    Leaving it at the checkpoint default (16.7 Mpx, ~16k tokens) would let a
    single GastroVision frame blow up the sequence.
    """
    from transformers import AutoProcessor
    return AutoProcessor.from_pretrained(
        cfg.model_id,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
        trust_remote_code=cfg.trust_remote_code,
    )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _worker_init(worker_id: int) -> None:
    """Give every worker its own stream, derived from torch's per-worker seed."""
    seed = torch.initial_seed() % 2 ** 31
    random.seed(seed + worker_id)
    np.random.seed((seed + worker_id) % 2 ** 32)


@dataclass
class SplitBundle:
    """Everything built for one split, kept together for logging."""
    name: str
    records: List[Record]
    dataset: EndoscopyDataset
    loader: DataLoader
    report: LoadReport
    balanced: bool = False
    class_counts: Optional[Dict[str, int]] = None
    class_weights: Optional[Dict[str, float]] = None


def build_dataloader(recs: List[Record],
                     processor,
                     cfg: Config,
                     split: str,
                     train: bool,
                     for_inference: bool = False,
                     verify: bool = False) -> Tuple[DataLoader, EndoscopyDataset, Dict[str, Any]]:
    lc: LoaderConfig = cfg.loader
    dataset = EndoscopyDataset(recs, processor)

    collator_cls = InferenceCollator if for_inference else QwenVLCollator
    collator = collator_cls(
        processor,
        max_length=cfg.processor.max_length,
        on_overflow=cfg.processor.on_overflow,
        verify=verify,
    )

    extras: Dict[str, Any] = {}
    sampler = None
    shuffle = False
    if train:
        if lc.balance:
            sampler, per_class, counts = build_sampler(
                recs, key=lc.balance_key, alpha=lc.balance_alpha,
                num_samples=lc.samples_per_epoch, replacement=lc.replacement,
                seed=lc.seed)
            extras = {"class_weights": per_class, "class_counts": dict(counts)}
        else:
            shuffle = True

    batch_size = lc.batch_size if train else (lc.eval_batch_size or lc.batch_size)
    workers = lc.num_workers

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collator,
        pin_memory=lc.pin_memory,
        drop_last=lc.drop_last if train else False,
        # These two are only legal with worker processes.
        prefetch_factor=lc.prefetch_factor if workers > 0 else None,
        persistent_workers=lc.persistent_workers if workers > 0 else False,
        worker_init_fn=_worker_init if workers > 0 else None,
        generator=torch.Generator().manual_seed(lc.seed),
    )
    return loader, dataset, extras


def build_all(cfg: Config,
              splits: Optional[List[str]] = None,
              processor=None,
              verify: bool = False) -> Tuple[Any, Dict[str, SplitBundle]]:
    """Load every split and return the processor plus one bundle per split."""
    seed_everything(cfg.loader.seed)
    processor = processor or build_processor(cfg.processor)

    names = splits or list(cfg.data.splits.keys())
    bundles: Dict[str, SplitBundle] = {}
    for name in names:
        recs, report = records_mod.load_split(name, cfg.data)
        is_train = (name == "train")
        loader, dataset, extras = build_dataloader(
            recs, processor, cfg, name, train=is_train, verify=verify)
        bundles[name] = SplitBundle(
            name=name, records=recs, dataset=dataset, loader=loader,
            report=report,
            balanced=is_train and cfg.loader.balance,
            class_counts=extras.get("class_counts"),
            class_weights=extras.get("class_weights"),
        )
    return processor, bundles


def to_device(batch: Dict[str, Any], device, dtype=None) -> Dict[str, Any]:
    """Move a batch to the device, dropping the meta payload."""
    out = {}
    for k, v in batch.items():
        if k == QwenVLCollator.META_KEY:
            continue
        if torch.is_tensor(v):
            if dtype is not None and v.is_floating_point():
                v = v.to(dtype)
            v = v.to(device, non_blocking=True)
        out[k] = v
    return out
