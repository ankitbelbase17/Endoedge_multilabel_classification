"""Endo_edge -- data pipeline for instruction tuning Qwen3-VL on GI endoscopy.

    from endoedge import Config, build_all
    cfg = Config()
    processor, bundles = build_all(cfg)
    for batch in bundles["train"].loader:
        ...
"""

from .config import Config, DataConfig, LoaderConfig, ProcessorConfig
from .collate import IGNORE_INDEX, InferenceCollator, QwenVLCollator
from .dataset import EndoscopyDataset
from .loader import SplitBundle, build_all, build_dataloader, build_processor, to_device
from .records import Record, load_all, load_split

__all__ = [
    "Config", "DataConfig", "LoaderConfig", "ProcessorConfig",
    "QwenVLCollator", "InferenceCollator", "IGNORE_INDEX",
    "EndoscopyDataset", "Record", "load_split", "load_all",
    "build_processor", "build_dataloader", "build_all", "SplitBundle",
    "to_device",
]
__version__ = "0.1.0"
