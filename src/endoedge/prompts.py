"""Prompt construction for Qwen3-VL chat formatting.

The instruction the corpus was built with is kept verbatim as the default so
JSONL rows and freshly built prompts stay identical. Everything here returns
Qwen-style message dicts with structured content parts; the image is attached
as a content part rather than a `<image>` string marker.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import schema
from .records import Record

# The instruction as written into the JSONL by scripts/02_build_jsonl.py.
DEFAULT_PROMPT = (
    "Report the findings in this GI endoscopy image as JSON with keys: "
    "landmark, landmark_certain, tract, abnormality_present, "
    "abnormality_type, grade. Use null where the image does not establish a "
    "value."
)

# Optional system turn. Off by default: the corpus was built without one, and
# adding it changes the prompt distribution the model is tuned on.
DEFAULT_SYSTEM = (
    "You are an endoscopy reporting assistant. Answer with a single JSON "
    "object and no other text."
)


def schema_hint() -> str:
    """A fuller instruction naming the closed vocabularies.

    Useful when evaluating an untuned checkpoint, which otherwise invents label
    names. Fine-tuning does not need it -- the vocabulary is learned from the
    targets -- so it is not the default.
    """
    return (
        DEFAULT_PROMPT + "\n"
        f"landmark is one of: {', '.join(schema.LANDMARKS)}, or null.\n"
        f"tract is one of: {', '.join(schema.TRACTS)}, or null.\n"
        f"abnormality_type is one of: {', '.join(schema.ABNORMALITY_TYPES)}, "
        "or null.\n"
        "landmark_certain is false when the image does not establish the "
        "anatomy."
    )


def build_messages(record: Record,
                   image: Any = None,
                   system: Optional[str] = None,
                   prompt: Optional[str] = None,
                   with_answer: bool = True) -> List[Dict[str, Any]]:
    """Build the chat messages for one record.

    `image` is passed through into the content part so the processor can find
    it. Pass the loaded PIL image when tokenising; pass None to build the text
    template alone.
    """
    messages: List[Dict[str, Any]] = []
    if system:
        messages.append({"role": "system",
                         "content": [{"type": "text", "text": system}]})

    content: List[Dict[str, Any]] = [{"type": "image"}]
    if image is not None:
        content[0]["image"] = image
    content.append({"type": "text", "text": prompt or record.prompt})
    messages.append({"role": "user", "content": content})

    if with_answer:
        messages.append({"role": "assistant",
                         "content": [{"type": "text", "text": record.answer}]})
    return messages


def render(processor, messages: List[Dict[str, Any]],
           add_generation_prompt: bool = False) -> str:
    """Apply the chat template without tokenising."""
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt)
