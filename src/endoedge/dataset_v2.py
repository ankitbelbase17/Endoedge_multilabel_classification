"""CSV-driven dataset and Qwen3-VL collator for the v2 nine-key schema.

The key-presence CSV (reports/schema_key_presence.csv) is the single source of
truth: it names every image, the value of each of the nine schema keys, and
which of them the annotation actually establishes. The target JSON is rebuilt
from the `val_*` columns, so the CSV and the training targets cannot drift.

Prompt construction lives here rather than in the dataset because the role
prompt is drawn once per BATCH and the paired/unpaired flag once per SAMPLE --
both need the global step, which only the collator sees.
"""

from __future__ import annotations

import csv
import json
import os
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset, Sampler

from .prompts_v2 import (SCHEMA_KEYS_V2, USER_INSTRUCTION, PromptSampler,
                         build_system)

IGNORE_INDEX = -100
BOOL = {"true": True, "false": False}


@dataclass
class RecordV2:
    image: str
    source: str
    orig_class: str
    split: str
    patient: str
    target: Dict[str, Any]
    present_keys: List[str]

    @property
    def answer(self) -> str:
        """Only the keys this sample's annotation establishes.

        Unsupported fields are OMITTED rather than emitted as null. Because the
        assistant turn never contains those tokens, they never enter the
        cross-entropy at all -- the masking is structural, so no separate loss
        mask is needed. The model therefore learns to emit a variable key set,
        which is what the paired prompt teaches explicitly.
        """
        sparse = {k: self.target[k] for k in self.present_keys}
        return json.dumps(sparse, ensure_ascii=False, sort_keys=True)


def _parse(key: str, raw: str) -> Any:
    if raw == "":
        return None
    if key in ("abnormality_present", "landmark_certain", "instrument_present"):
        return BOOL[raw]
    return raw


def load_csv(path: str, split: Optional[str] = None) -> List[RecordV2]:
    """Read the key-presence CSV back into records."""
    out: List[RecordV2] = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if split is not None and row["split"] != split:
                continue
            target = {k: _parse(k, row["val_" + k]) for k in SCHEMA_KEYS_V2}
            present = [k for k in SCHEMA_KEYS_V2 if row["has_" + k] == "yes"]
            out.append(RecordV2(image=row["image_path"], source=row["source"],
                                orig_class=row["orig_class"], split=row["split"],
                                patient=row["patient"], target=target,
                                present_keys=present))
    if not out:
        raise ValueError(f"no rows for split={split!r} in {path}")
    return out


class EndoEdgeDatasetV2(Dataset):
    """Yields the record plus the decoded image; text is built in the collator."""

    def __init__(self, records: Sequence[RecordV2]):
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        r = self.records[i]
        with Image.open(r.image) as im:
            image = im.convert("RGB")
        return {"record": r, "image": image, "index": i}


class BalancedSourceSampler(Sampler):
    """Index stream in which every batch holds ~equal counts from each corpus.

    GastroVision 8,000 / HyperKvasir 10,662 / LIMUC 11,276 are unequal, so a
    plain shuffle gives LIMUC-heavy batches. This draws round-robin from three
    per-source shuffled pools, cycling short pools so the epoch length is set by
    the LARGEST source -- every image from the biggest corpus is still seen once
    per epoch, and the smaller ones repeat rather than being truncated.
    """

    def __init__(self, records: Sequence[RecordV2], batch_size: int,
                 seed: int = 0, drop_last: bool = True):
        self.by_src: Dict[str, List[int]] = {}
        for i, r in enumerate(records):
            self.by_src.setdefault(r.source, []).append(i)
        self.sources = sorted(self.by_src)
        self.batch_size = batch_size
        self.seed = seed
        self.drop_last = drop_last
        self.epoch = 0
        self._n = max(len(v) for v in self.by_src.values()) * len(self.sources)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return (self._n // self.batch_size) * self.batch_size if self.drop_last else self._n

    def __iter__(self):
        rng = random.Random(self.seed * 1_000_003 + self.epoch)
        pools = {}
        for s in self.sources:
            idx = list(self.by_src[s])
            rng.shuffle(idx)
            pools[s] = idx
        cursors = {s: 0 for s in self.sources}
        out: List[int] = []
        target = len(self)
        while len(out) < target:
            for s in self.sources:                    # round-robin -> balanced
                if len(out) >= target:
                    break
                c = cursors[s]
                if c >= len(pools[s]):                # exhausted: reshuffle+cycle
                    rng.shuffle(pools[s])
                    c = cursors[s] = 0
                out.append(pools[s][c])
                cursors[s] = c + 1
        return iter(out)


class PairedCollator:
    """Build a Qwen3-VL training batch with mixed paired/unpaired conditioning.

    `set_step(n)` must be called before each batch so the prompt draws are a
    deterministic function of the global step -- that is what makes a resumed
    run reproduce the schedule it would have had.
    """

    META_KEY = "meta"

    def __init__(self, processor, sampler: PromptSampler, max_length: int = 1024,
                 train: bool = True, keep_meta: bool = True):
        self.processor = processor
        self.tok = processor.tokenizer
        self.sampler = sampler
        self.max_length = max_length
        self.train = train
        self.keep_meta = keep_meta
        self.step = 0
        self.image_token_id = getattr(processor, "image_token_id", None)
        self.tok.padding_side = "right" if train else "left"

    def set_step(self, step: int) -> None:
        self.step = int(step)

    # -- text ------------------------------------------------------------
    def _texts(self, rec: RecordV2, role: str, paired: bool):
        system = build_system(role, paired, rec.present_keys)
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": USER_INSTRUCTION}]},
        ]
        prompt = self.processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        full = self.processor.apply_chat_template(
            msgs + [{"role": "assistant",
                     "content": [{"type": "text", "text": rec.answer}]}],
            tokenize=False, add_generation_prompt=False)
        return prompt, full

    def _n_response(self, full: str, prompt: str) -> int:
        if not full.startswith(prompt):
            raise ValueError("chat template is not prefix-stable; label masking "
                             "cannot be located arithmetically")
        n = (len(self.tok(full, add_special_tokens=False).input_ids)
             - len(self.tok(prompt, add_special_tokens=False).input_ids))
        if n <= 0:
            raise ValueError(f"empty response span ({n})")
        return n

    # -- main ------------------------------------------------------------
    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        role = self.sampler.role_for_batch(self.step)
        flags = [self.sampler.paired_for_sample(self.step, s["index"])
                 for s in samples]

        texts_p, texts_f = [], []
        for s, paired in zip(samples, flags):
            p, f = self._texts(s["record"], role, paired)
            texts_p.append(p)
            texts_f.append(f)

        images = [s["image"] for s in samples]
        if not self.train:
            enc = self.processor(text=texts_p, images=images, padding=True,
                                 return_tensors="pt")
            batch = dict(enc)
            if self.keep_meta:
                batch[self.META_KEY] = {
                    "records": [s["record"] for s in samples],
                    "paired": flags, "role": role,
                    "targets": [s["record"].answer for s in samples]}
            return batch

        n_resp = [self._n_response(f, p) for f, p in zip(texts_f, texts_p)]
        enc = self.processor(text=texts_f, images=images, padding=True,
                             return_tensors="pt")

        input_ids, attn = enc["input_ids"], enc["attention_mask"]
        if input_ids.shape[1] > self.max_length:
            raise ValueError(f"sequence length {input_ids.shape[1]} exceeds "
                             f"max_length {self.max_length}; lower max_pixels")

        labels = input_ids.clone()
        labels[attn == 0] = IGNORE_INDEX
        for i, (L, n) in enumerate(zip(attn.sum(1).tolist(), n_resp)):
            labels[i, :L - n] = IGNORE_INDEX
        if self.image_token_id is not None:
            labels[input_ids == self.image_token_id] = IGNORE_INDEX

        batch: Dict[str, Any] = dict(enc)
        batch["labels"] = labels
        if self.keep_meta:
            batch[self.META_KEY] = {
                "records": [s["record"] for s in samples],
                "paired": flags, "role": role,
                "n_paired": sum(flags), "batch_size": len(samples)}
        return batch

    @staticmethod
    def strip_meta(batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in batch.items() if k != PairedCollator.META_KEY}
