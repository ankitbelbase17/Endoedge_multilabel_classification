"""Batch collation and label masking for Qwen3-VL supervised fine-tuning.

Loss is taken over the assistant JSON only. The prompt -- system turn, image
tokens, instruction, and the `<|im_start|>assistant` header -- is masked to
-100 so the model is never trained to reproduce its own input.

The response span is located arithmetically rather than by pattern matching.
Qwen3-VL's chat template makes the generation prompt an exact string prefix of
the full conversation, and tokenising a prefix of that template yields an exact
token prefix, so

    n_response = len(tok(text_full)) - len(tok(text_prompt))

counts the trailing tokens that belong to the answer. Image expansion happens
earlier in the string and cancels in the difference, so this is computed on the
cheap un-expanded text. `verify=True` decodes the surviving labels back and
asserts they equal the target JSON, which turns any template change into a
loud failure here instead of a silently mistrained model.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch

IGNORE_INDEX = -100


@dataclass
class CollateStats:
    """Per-batch shape and budget numbers, for the inspection log."""
    batch_size: int = 0
    seq_len: int = 0
    visual_tokens: List[int] = None
    response_tokens: List[int] = None
    unpadded_lens: List[int] = None
    skipped: int = 0

    def __post_init__(self):
        self.visual_tokens = self.visual_tokens or []
        self.response_tokens = self.response_tokens or []
        self.unpadded_lens = self.unpadded_lens or []


class QwenVLCollator:
    """Turn a list of dataset samples into a Qwen3-VL training batch.

    Produces input_ids, attention_mask, labels, pixel_values, image_grid_thw.
    `meta` carries the source records and the batch stats; strip it before the
    dict goes into the model.
    """

    META_KEY = "meta"

    def __init__(self,
                 processor,
                 max_length: int = 1024,
                 on_overflow: str = "error",
                 verify: bool = False,
                 pad_to_multiple_of: Optional[int] = None,
                 keep_meta: bool = True):
        if on_overflow not in ("error", "warn", "skip"):
            raise ValueError(f"on_overflow must be error|warn|skip, got {on_overflow!r}")
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.max_length = max_length
        self.on_overflow = on_overflow
        self.verify = verify
        self.pad_to_multiple_of = pad_to_multiple_of
        self.keep_meta = keep_meta

        self.image_token_id = getattr(processor, "image_token_id", None)
        self.pad_token_id = self.tokenizer.pad_token_id
        if self.pad_token_id is None:
            self.pad_token_id = self.tokenizer.eos_token_id

        # Right padding: the answer then sits at [L - n_response, L) for every
        # row, which is what the masking below assumes.
        if self.tokenizer.padding_side != "right":
            self.tokenizer.padding_side = "right"

    # -- helpers ----------------------------------------------------------

    def _n_response_tokens(self, text_full: str, text_prompt: str) -> int:
        if not text_full.startswith(text_prompt):
            raise ValueError(
                "chat template is not prefix-stable: the generation prompt is "
                "not a string prefix of the full conversation. Label masking "
                "cannot be located arithmetically -- check the template for "
                f"{self.processor.__class__.__name__}.")
        n_full = len(self.tokenizer(text_full, add_special_tokens=False).input_ids)
        n_prompt = len(self.tokenizer(text_prompt, add_special_tokens=False).input_ids)
        n = n_full - n_prompt
        if n <= 0:
            raise ValueError(f"empty response span (n_full={n_full}, n_prompt={n_prompt})")
        return n

    def _encode(self, texts: List[str], images: List[Any]) -> Dict[str, torch.Tensor]:
        return self.processor(
            text=texts,
            images=images,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )

    # -- main -------------------------------------------------------------

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        stats = CollateStats()

        texts = [s["text_full"] for s in samples]
        images = [s["image"] for s in samples]
        n_resp = [self._n_response_tokens(s["text_full"], s["text_prompt"])
                  for s in samples]

        enc = self._encode(texts, images)

        # Overflow can only come from the visual budget; if max_pixels is set
        # sanely it never fires. Truncating from the right would delete the
        # answer, so we never silently truncate.
        if enc["input_ids"].shape[1] > self.max_length:
            over = enc["input_ids"].shape[1]
            msg = (f"sequence length {over} exceeds max_length {self.max_length}; "
                   f"lower processor.max_pixels or raise max_length")
            if self.on_overflow == "error":
                raise ValueError(msg)
            if self.on_overflow == "warn":
                warnings.warn(msg)
            else:
                keep = [i for i, n in enumerate(enc["attention_mask"].sum(1).tolist())
                        if n <= self.max_length]
                stats.skipped = len(samples) - len(keep)
                if not keep:
                    raise ValueError(msg + " -- every sample in the batch overflowed")
                samples = [samples[i] for i in keep]
                n_resp = [n_resp[i] for i in keep]
                enc = self._encode([s["text_full"] for s in samples],
                                   [s["image"] for s in samples])

        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]

        labels = input_ids.clone()
        labels[attention_mask == 0] = IGNORE_INDEX          # padding
        lengths = attention_mask.sum(dim=1)
        for i, (L, n) in enumerate(zip(lengths.tolist(), n_resp)):
            labels[i, :L - n] = IGNORE_INDEX                # prompt + image
        if self.image_token_id is not None:                 # belt and braces
            labels[input_ids == self.image_token_id] = IGNORE_INDEX

        if self.verify:
            self._verify(labels, samples)

        # Forward every tensor the processor produced. Qwen3-VL's forward wants
        # more than the obvious four -- mm_token_type_ids among them -- and the
        # exact set moves between transformers versions, so nothing is
        # hardcoded here.
        batch: Dict[str, Any] = dict(enc)
        batch["input_ids"] = input_ids
        batch["attention_mask"] = attention_mask
        batch["labels"] = labels

        stats.batch_size = input_ids.shape[0]
        stats.seq_len = input_ids.shape[1]
        stats.unpadded_lens = lengths.tolist()
        stats.response_tokens = list(n_resp)
        if self.image_token_id is not None:
            stats.visual_tokens = (input_ids == self.image_token_id).sum(1).tolist()

        if self.keep_meta:
            batch[self.META_KEY] = {
                "records": [s["record"] for s in samples],
                "texts_full": texts,
                "texts_prompt": [s["text_prompt"] for s in samples],
                "stats": stats,
            }
        return batch

    def _verify(self, labels: torch.Tensor, samples: List[Dict[str, Any]]) -> None:
        """Decode the unmasked span and assert it is exactly the target JSON."""
        for i, s in enumerate(samples):
            kept = labels[i][labels[i] != IGNORE_INDEX]
            got = self.tokenizer.decode(kept, skip_special_tokens=True).strip()
            want = s["record"].answer.strip()
            if got != want:
                raise AssertionError(
                    "label masking is misaligned.\n"
                    f"  image:    {s['record'].image}\n"
                    f"  expected: {want}\n"
                    f"  decoded:  {got}")

    # -- convenience ------------------------------------------------------

    @staticmethod
    def strip_meta(batch: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Model-ready view of a batch."""
        return {k: v for k, v in batch.items() if k != QwenVLCollator.META_KEY}


class InferenceCollator(QwenVLCollator):
    """Prompt-only batches for generation, left-padded, with no labels."""

    def __init__(self, processor, **kw):
        super().__init__(processor, **kw)
        # Generation reads the last position of every row, so pad on the left.
        self.tokenizer.padding_side = "left"

    def __call__(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        texts = [s["text_prompt"] for s in samples]
        images = [s["image"] for s in samples]
        enc = self._encode(texts, images)
        batch = {k: v for k, v in enc.items()}
        if self.keep_meta:
            batch[self.META_KEY] = {
                "records": [s["record"] for s in samples],
                "texts_prompt": texts,
                "targets": [s["record"].answer for s in samples],
            }
        return batch
