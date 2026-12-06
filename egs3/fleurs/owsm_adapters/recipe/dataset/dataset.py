"""One split of one FLEURS language, in the fields OWSM's S2T preprocessor expects.

Each item is::

    {
        "speech":    float32 waveform at 16 kHz,
        "text":      "<lang><task><notimestamps> transcription"  (decoder target),
        "text_prev": "<na>"                                      (no prompt),
        "text_ctc":  "transcription"                             (CTC target),
    }

``espnet2.train.preprocessor.S2TPreprocessor`` (configured in
conf/training.yaml) tokenizes the three text fields and pads the audio to the
30 s window OWSM was trained with.
"""

from __future__ import annotations

import csv
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from torch.utils.data import Dataset as TorchDataset

from .builder import CONFIG, language_dir, resolve_corpus_dir

logger = logging.getLogger(__name__)

_DATASET_CFG = CONFIG["dataset"]
_SPLIT_ALIASES: dict[str, str] = {str(k): str(v) for k, v in _DATASET_CFG["split_aliases"].items()}
_TSV_COLUMNS: list[str] = [str(c) for c in _DATASET_CFG["tsv_columns"]]
SAMPLING_RATE = int(_DATASET_CFG["sampling_rate"])


@dataclass(frozen=True)
class FLEURSExample:
    """One row of a FLEURS tsv file."""

    audio_path: Path
    text: str


def read_split(lang_dir: Path, split: str, text_column: str) -> list[FLEURSExample]:
    """Parse ``<split>.tsv`` and keep the rows whose wav file exists."""
    tsv_path = lang_dir / f"{split}.tsv"
    audio_dir = lang_dir / "audio" / split
    if not tsv_path.is_file() or not audio_dir.is_dir():
        raise FileNotFoundError(
            f"FLEURS split '{split}' not found: expected {tsv_path} and {audio_dir}/. "
            "See dataset/config.yaml for where the corpus is looked up."
        )
    if text_column not in _TSV_COLUMNS:
        raise ValueError(f"text_column must be one of {_TSV_COLUMNS}, got '{text_column}'")

    # One directory listing instead of one stat() per row: on a parallel file
    # system the per-file checks take minutes for a few thousand rows.
    available = {entry.name for entry in os.scandir(audio_dir) if entry.is_file()}

    examples: list[FLEURSExample] = []
    skipped = 0
    with tsv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) != len(_TSV_COLUMNS):
                skipped += 1
                continue
            fields = dict(zip(_TSV_COLUMNS, row))
            text = fields[text_column].strip()
            if not text or fields["filename"] not in available:
                skipped += 1
                continue
            examples.append(FLEURSExample(audio_path=audio_dir / fields["filename"], text=text))

    if not examples:
        raise RuntimeError(f"No usable rows in {tsv_path}")
    if skipped:
        logger.warning("%s: skipped %d rows without audio/text", tsv_path, skipped)
    return examples


class FLEURSDataset(TorchDataset):
    """Torch dataset over one split of one FLEURS language.

    Args:
        split: ``train``, ``dev`` (alias ``validation``) or ``test``.
        lang: FLEURS config name, ``<language>_<region>`` such as ``en_us``.
        lang_sym: OWSM language token, e.g. ``<eng>`` (ISO 639-3 in angle brackets).
        task_sym: OWSM task token, ``<asr>`` for transcription.
        corpus_dir: Corpus root; when omitted ``$FLEURS`` and then the shared
            course copy are searched (see dataset/config.yaml).
        text_column: Which tsv column is the target text. ``transcription`` is
            FLEURS's normalized (lower-cased, unpunctuated) text.

    Examples:
        >>> ds = FLEURSDataset(split="test", lang="en_us", lang_sym="<eng>", task_sym="<asr>")
        >>> sorted(ds[0].keys())
        ['speech', 'text', 'text_ctc', 'text_prev']
    """

    def __init__(
        self,
        *,
        split: str,
        lang: str = "en_us",
        lang_sym: str = "<eng>",
        task_sym: str = "<asr>",
        corpus_dir: str | os.PathLike | None = None,
        text_column: str = "transcription",
    ) -> None:
        split = str(split)
        if split not in _SPLIT_ALIASES:
            raise ValueError(f"Unknown split '{split}'. Expected one of {sorted(_SPLIT_ALIASES)}")
        self.split = _SPLIT_ALIASES[split]
        self.lang = str(lang)
        self.lang_sym = str(lang_sym)
        self.task_sym = str(task_sym)

        self.corpus_dir = resolve_corpus_dir(self.lang, corpus_dir)
        self.lang_dir = language_dir(self.corpus_dir, self.lang)
        self._examples = read_split(self.lang_dir, self.split, str(text_column))
        logger.info(
            "FLEURS %s/%s: %d utterances from %s", self.lang, self.split, len(self), self.lang_dir
        )

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        example = self._examples[int(idx)]
        speech, rate = sf.read(str(example.audio_path), dtype="float32")
        if rate != SAMPLING_RATE:
            raise ValueError(f"{example.audio_path}: expected {SAMPLING_RATE} Hz, got {rate}")
        if speech.ndim > 1:
            speech = speech.mean(axis=1)
        return {
            "speech": np.asarray(speech, dtype=np.float32),
            "text": f"{self.lang_sym}{self.task_sym}<notimestamps> {example.text}",
            "text_prev": "<na>",
            "text_ctc": example.text,
        }
