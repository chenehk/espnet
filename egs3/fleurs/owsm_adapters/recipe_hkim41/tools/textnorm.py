"""Text normalizers used to score one hypothesis/reference pair several ways.

- ``recipe``: ``src.inference.normalize_text`` (NFKC, lower-case, punctuation except
  apostrophes removed) — what every FLEURS number in this project uses so far.
- ``whisper_basic``: Whisper's ``BasicTextNormalizer`` (lower-case, drops bracketed
  spans, symbols and diacritics marks), the usual choice for non-English OWSM/Whisper
  evaluations.
- ``whisper_en``: Whisper's ``EnglishTextNormalizer`` (spelling map, numbers, contractions);
  English only.

The Whisper classes come from ``transformers``; the English spelling map is
``data/normalizers/whisper_english.json`` (copied from openai/whisper, MIT).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Callable

import jiwer
from transformers.models.whisper.english_normalizer import (
    BasicTextNormalizer,
    EnglishTextNormalizer,
)

from src.inference import normalize_text

_SPELLING = Path(__file__).resolve().parents[1] / "data/normalizers/whisper_english.json"


@lru_cache(maxsize=None)
def get_normalizers(english: bool) -> dict[str, Callable[[str], str]]:
    norms = {"recipe": normalize_text, "whisper_basic": BasicTextNormalizer()}
    if english:
        norms["whisper_en"] = EnglishTextNormalizer(json.loads(_SPELLING.read_text()))
    return norms


def score(refs: list[str], hyps: list[str], english: bool) -> dict[str, dict[str, float]]:
    """WER and CER (in %) of the corpus under every normalizer."""
    out = {}
    for name, norm in get_normalizers(english).items():
        r = [norm(x) for x in refs]
        h = [norm(x) for x in hyps]
        keep = [i for i, x in enumerate(r) if x.strip()]  # jiwer rejects empty references
        r = [r[i] for i in keep]
        h = [h[i] for i in keep]
        out[name] = {
            "WER": round(100 * jiwer.wer(r, h), 2),
            "CER": round(100 * jiwer.cer(r, h), 2),
            "n_utts": len(keep),
        }
    return out
