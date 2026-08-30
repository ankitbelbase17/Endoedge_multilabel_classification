"""torch Dataset over the Endo_edge records.

The dataset does the per-sample work that parallelises cleanly across workers:
decode the image and render the two chat strings. Tokenisation and the vision
patch embedding happen in the collator, batched.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from PIL import Image, ImageFile
from torch.utils.data import Dataset

from . import prompts
from .records import Record

# A handful of endoscopy JPEGs carry truncated trailers; decode them rather
# than crashing an epoch.
ImageFile.LOAD_TRUNCATED_IMAGES = True


class EndoscopyDataset(Dataset):
    """Yields one un-tokenised sample per image.

    Each item is a dict:
        image        PIL.Image, RGB
        text_full    chat string including the assistant JSON
        text_prompt  chat string up to the assistant header (generation prompt)
        record       the source Record, for logging and per-class metrics
    """

    def __init__(self,
                 records: List[Record],
                 processor,
                 system: Optional[str] = None,
                 prompt_override: Optional[str] = None,
                 transform: Optional[Callable[[Image.Image], Image.Image]] = None,
                 load_images: bool = True):
        self.records = records
        self.processor = processor
        self.system = system
        self.prompt_override = prompt_override
        self.transform = transform
        self.load_images = load_images

    def __len__(self) -> int:
        return len(self.records)

    def load_image(self, path: str) -> Image.Image:
        with Image.open(path) as im:
            # Endoscopy frames are RGB already, but LIMUC ships BMP and a few
            # HyperKvasir files carry a palette; normalise so the processor
            # always sees three channels.
            return im.convert("RGB")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]

        image = None
        if self.load_images:
            image = self.load_image(rec.image)
            if self.transform is not None:
                image = self.transform(image)

        # The text template is rendered with no image object attached: the
        # `<|image_pad|>` placeholder is what the template emits, and the
        # processor expands it against the real image later. Rendering it
        # unattached keeps the two strings cheap and worker-safe.
        msgs_full = prompts.build_messages(
            rec, image=None, system=self.system,
            prompt=self.prompt_override, with_answer=True)
        msgs_prompt = prompts.build_messages(
            rec, image=None, system=self.system,
            prompt=self.prompt_override, with_answer=False)

        text_full = prompts.render(self.processor, msgs_full)
        text_prompt = prompts.render(self.processor, msgs_prompt,
                                     add_generation_prompt=True)

        return {"image": image,
                "text_full": text_full,
                "text_prompt": text_prompt,
                "record": rec}
