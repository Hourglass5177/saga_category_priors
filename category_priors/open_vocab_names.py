"""Fixed noun prompts for the open-vocabulary 2D front-ends and the name -> SAGA20 class map.

The front-ends (``tools/open_vocab_2d.py``) prompt with the keys of ``PROMPTS``; every mask
keeps the prompt (or, for the VLM-tagged front-end, the free-text name) it came from, and
evaluation maps it back with ``name_to_class``. Free-text names that are not in ``PROMPTS``
need an explicit map (``--name-map``, built once per run by the language model and checked by
hand); anything unmapped is "other".
"""
from __future__ import annotations

import json
from pathlib import Path

# prompt -> SAGA20 class (fixed before any result was seen; synonyms only, no tuning)
PROMPTS: dict[str, str] = {
    "chair": "chair", "table": "table", "desk": "table",
    "plant": "plant", "potted plant": "plant",
    "tv": "tv", "television": "tv", "monitor": "tv",
    "painting": "painting", "picture": "painting", "poster": "painting",
    "sofa": "sofa", "couch": "sofa",
    "cabinet": "cabinet", "shelf": "cabinet", "bookshelf": "cabinet", "cupboard": "cabinet",
    "bed": "bed",
    "socket": "socket", "power outlet": "socket", "electrical socket": "socket",
    "power strip": "socket",
    "book": "book",
    "switch": "switch", "light switch": "switch",
    "door": "door", "window": "window",
    "lamp": "lamp", "desk lamp": "lamp", "floor lamp": "lamp",
    "speaker": "speaker", "loudspeaker": "speaker",
    "fan": "fan", "refrigerator": "refrigerator", "fridge": "refrigerator",
    "cup": "cup", "mug": "cup",
    "phone": "phone", "cell phone": "phone", "telephone": "phone",
    "trash can": "trash can", "waste bin": "trash can", "trash bin": "trash can",
}

# the advisor's small-object classes (Tail3DGS-Bench target classes)
SMALL_TARGETS = ("cup", "socket", "phone", "speaker", "switch", "book", "lamp", "trash can")


def normalise(name: str) -> str:
    name = " ".join(name.lower().strip().strip(".").split())
    for article in ("a ", "an ", "the "):
        if name.startswith(article):
            name = name[len(article):]
    return name


def load_name_map(path: Path | None) -> dict[str, str | None]:
    if path is None:
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {normalise(k): v for k, v in raw.items()}


def name_to_class(name: str, extra: dict[str, str | None] | None = None) -> str | None:
    key = normalise(name)
    if key in PROMPTS:
        return PROMPTS[key]
    if extra and key in extra:
        return extra[key]
    if key.endswith("s") and key[:-1] in PROMPTS:      # plural of a prompt ("books")
        return PROMPTS[key[:-1]]
    return None
