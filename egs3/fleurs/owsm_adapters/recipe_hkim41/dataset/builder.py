"""Locate and validate one language of FLEURS.

The recipe reads FLEURS in the layout of the Hugging Face repository
``google/fleurs``::

    <corpus_dir>/data/<lang>/train.tsv
    <corpus_dir>/data/<lang>/dev.tsv
    <corpus_dir>/data/<lang>/test.tsv
    <corpus_dir>/data/<lang>/audio/{train,dev,test}/*.wav

so there is no separate build step: ``is_built``/``build`` delegate to
``is_source_prepared``/``prepare_source`` (the raw-passthrough pattern). The
builder never downloads: the corpus is provided for the class.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable, Iterator

from omegaconf import OmegaConf

from espnet3.components.data.dataset_builder import DatasetBuilder

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
CONFIG = OmegaConf.to_container(OmegaConf.load(_CONFIG_PATH), resolve=True)
_BUILDER_CFG = CONFIG["builder"]

REQUIRED_SPLITS: tuple[str, ...] = tuple(str(s) for s in _BUILDER_CFG["required_splits"])


def iter_corpus_candidates(corpus_dir: str | os.PathLike | None = None) -> Iterator[Path]:
    """Yield corpus roots to search: explicit arg, $FLEURS, shared default."""
    if corpus_dir:
        yield Path(corpus_dir).expanduser()
    env_value = os.environ.get(str(_BUILDER_CFG["source_env_var"]))
    if env_value:
        yield Path(env_value).expanduser()
    yield Path(str(_BUILDER_CFG["default_corpus_dir"]))


def language_dir(corpus_dir: Path, lang: str) -> Path:
    """Directory holding the tsv files and audio/ of one FLEURS language."""
    return Path(corpus_dir) / "data" / lang


def missing_required_splits(lang_dir: Path, splits: Iterable[str] = REQUIRED_SPLITS) -> list[str]:
    """Return the required splits whose tsv or audio directory is missing."""
    missing = []
    for split in splits:
        tsv = lang_dir / f"{split}.tsv"
        audio_dir = lang_dir / "audio" / split
        if not tsv.is_file() or not audio_dir.is_dir():
            missing.append(split)
    return missing


def resolve_corpus_dir(lang: str, corpus_dir: str | os.PathLike | None = None) -> Path:
    """Return the first candidate corpus root that holds ``data/<lang>``.

    When no candidate has the language, the first candidate is returned so the
    error message can name where it was expected.
    """
    candidates = list(iter_corpus_candidates(corpus_dir))
    for candidate in candidates:
        if not missing_required_splits(language_dir(candidate, lang)):
            return candidate.resolve()
    return candidates[0].resolve()


def _how_to_get(lang: str, corpus_root: Path) -> str:
    return (
        f"FLEURS language '{lang}' was not found under {language_dir(corpus_root, lang)}.\n"
        "Searched (in order): "
        + ", ".join(str(c) for c in iter_corpus_candidates(corpus_root))
        + "\nThe class copy lives in the default directory (dataset/config.yaml); "
        "point `dataset_dir` in conf/training.yaml (or $FLEURS) at a directory "
        "with the same data/<lang>/ layout to use another copy."
    )


class FLEURSBuilder(DatasetBuilder):
    """Validate that the FLEURS source for one language is on disk.

    All four methods take the keyword arguments of the ``create_dataset:``
    block of the training config: ``lang`` and ``corpus_dir``.
    """

    def is_source_prepared(
        self,
        lang: str = "en_us",
        corpus_dir: str | os.PathLike | None = None,
        **_kwargs,
    ) -> bool:
        """Cheap check: do the tsv files and audio directories exist?"""
        corpus_root = resolve_corpus_dir(lang, corpus_dir)
        return not missing_required_splits(language_dir(corpus_root, lang))

    def prepare_source(
        self,
        lang: str = "en_us",
        corpus_dir: str | os.PathLike | None = None,
        **_kwargs,
    ) -> None:
        """Explain where the corpus is expected; nothing is downloaded."""
        corpus_root = resolve_corpus_dir(lang, corpus_dir)
        if not missing_required_splits(language_dir(corpus_root, lang)):
            return
        logger.warning(_how_to_get(lang, corpus_root))
        raise FileNotFoundError(_how_to_get(lang, corpus_root))

    def is_built(self, **kwargs) -> bool:
        """The corpus is read as-is, so being prepared is being built."""
        return self.is_source_prepared(**kwargs)

    def build(self, **kwargs) -> None:
        """No-op build for the raw-directory-backed corpus."""
        self.prepare_source(**kwargs)
