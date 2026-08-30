"""Class-balanced sampling for a long-tailed corpus.

The finding distribution spans ulcerative_colitis at 6,022 images down to ulcer
and hemorrhoids at 6. Uniform sampling gives the tail no gradient worth the
name. Weights are

    w(class) = (1 / count(class)) ** alpha

normalised over the dataset, so alpha=0 is the natural distribution, alpha=1 is
fully balanced, and alpha=0.5 is inverse-square-root frequency -- the usual
compromise, which lifts the tail without letting six images dominate an epoch.

Sampling is the data-side half of the long-tail fix. It pairs with a
class-balanced or focal objective on the loss side, and results should still be
read as macro-F1 with per-class recall rather than accuracy.
"""

from __future__ import annotations

import collections
import math
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import WeightedRandomSampler

from . import schema
from .records import Record


def group_of(records: Iterable[Record], key: str = "combined") -> List[str]:
    fn = schema.GROUP_KEYS[key]
    return [fn(r.target) for r in records]


def class_weights(records: List[Record],
                  key: str = "combined",
                  alpha: float = 0.5) -> Tuple[List[float], Dict[str, float], collections.Counter]:
    """Per-record sampling weight, the per-class weight, and the raw counts."""
    groups = group_of(records, key)
    counts = collections.Counter(groups)
    per_class = {g: (1.0 / n) ** alpha for g, n in counts.items()}
    weights = [per_class[g] for g in groups]
    total = sum(weights)
    weights = [w / total * len(weights) for w in weights]   # mean weight 1.0
    return weights, per_class, counts


def build_sampler(records: List[Record],
                  key: str = "combined",
                  alpha: float = 0.5,
                  num_samples: Optional[int] = None,
                  replacement: bool = True,
                  seed: int = 0) -> Tuple[WeightedRandomSampler, Dict[str, float], collections.Counter]:
    weights, per_class, counts = class_weights(records, key, alpha)
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples or len(records),
        replacement=replacement,
        generator=generator,
    )
    return sampler, per_class, counts


def expected_counts(records: List[Record],
                    key: str = "combined",
                    alpha: float = 0.5,
                    num_samples: Optional[int] = None) -> Dict[str, float]:
    """Expected draws per class in one balanced epoch, without sampling.

    Lets the report show what balancing will actually do before a run starts.
    """
    weights, _, counts = class_weights(records, key, alpha)
    groups = group_of(records, key)
    n = num_samples or len(records)
    total = sum(weights)
    out: Dict[str, float] = collections.defaultdict(float)
    for g, w in zip(groups, weights):
        out[g] += w / total * n
    return dict(out)


def effective_number_weights(counts: Dict[str, int], beta: float = 0.999
                             ) -> Dict[str, float]:
    """Cui et al. class-balanced weights, for the loss rather than the sampler.

    Provided here so the loss side can share the same counts the sampler used;
    nothing in the dataloader calls it.
    """
    return {g: (1.0 - beta) / (1.0 - math.pow(beta, max(1, n)))
            for g, n in counts.items()}
