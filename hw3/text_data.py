"""Load selected CLINC150 intents without exposing labels to the encoder."""

import json
from pathlib import Path
from urllib.request import urlopen

import numpy as np


def load_intents(
    cache: Path, url: str, intents: tuple[str, ...],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Keep the original test split and reject duplicate utterances."""
    path = cache / "clinc150.json"

    if path.is_file():
        source = json.loads(path.read_bytes())
    else:
        with urlopen(url, timeout=30) as response:
            payload = response.read()
        source = json.loads(payload)
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    texts, labels, held_out = [], [], []
    seen = set()
    for part in ("train", "val", "test"):
        for text, intent in source[part]:
            if intent not in intents:
                continue
            key = " ".join(text.casefold().split())
            if key in seen:
                raise ValueError("Duplicate utterance in the selected sample")
            seen.add(key)
            texts.append(text)
            labels.append(intents.index(intent))
            held_out.append(part == "test")

    return texts, np.array(labels), np.array(held_out, dtype=bool)
