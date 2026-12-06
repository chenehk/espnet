"""Inference helpers: load a (fine-tuned) OWSM model and shape its outputs.

``load_speech2text`` is the ``model._target_`` of conf/inference*.yaml and
is also used by src/compare_models.py. ``build_output`` is the
``output_fn`` the ``infer`` stage calls once per utterance.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import torch

from espnet2.bin.s2t_inference import Speech2Text

from src.adapters import add_adapters

_LIGHTNING_PREFIXES = ("model.", "s2t_model.")


def load_finetuned_state_dict(checkpoint: str | Path) -> dict[str, torch.Tensor]:
    """Read a checkpoint written by the ``train`` stage as an S2T state dict.

    Handles both the Lightning files (``last.ckpt``, ``step*.ckpt``,
    ``epoch*_step*_valid.acc.ckpt``: a dict with ``state_dict``) and the
    averaged ``valid.acc.ave_*best.pth`` (a bare state dict). Keys carry the
    wrapper's ``s2t_model.`` prefix, which the ESPnet2 model does not expect.
    """
    # weights_only=False: Lightning checkpoints pickle callback/optimizer state
    # besides tensors; these files are produced locally by this recipe.
    loaded = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    state_dict = loaded.get("state_dict", loaded) if isinstance(loaded, dict) else loaded

    stripped: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        for prefix in _LIGHTNING_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
        stripped[key] = value
    return stripped


def load_speech2text(
    *,
    model_tag: str,
    checkpoint: str | Path | None = None,
    lang_sym: str = "<eng>",
    task_sym: str = "<asr>",
    device: str = "cpu",
    adapter: dict | None = None,
    **speech2text_kwargs: Any,
) -> Speech2Text:
    """Build OWSM's ``Speech2Text`` and optionally overwrite its weights.

    Args:
        model_tag: Published model the training started from.
        checkpoint: Checkpoint from ``${exp_dir}``; ``None`` keeps the
            pretrained weights (used by conf/inference_pretrained.yaml).
        lang_sym, task_sym: Default prompt tokens for decoding.
        device: ``cpu`` or ``cuda[:N]``; the infer stage fills this in.
        adapter: The training run's adapter config, inserted before loading
            ``checkpoint`` so its adapter weights have somewhere to go.
        **speech2text_kwargs: Extra ``Speech2Text`` options such as ``beam_size``.
    """
    model = Speech2Text.from_pretrained(
        model_tag=model_tag,
        lang_sym=lang_sym,
        task_sym=task_sym,
        device=str(device),
        **speech2text_kwargs,
    )
    if adapter:
        add_adapters(model.s2t_model, adapter)
    if checkpoint:
        model.s2t_model.load_state_dict(load_finetuned_state_dict(checkpoint))
        model.s2t_model.to(model.device).eval()
    return model


_PUNCT_RE = re.compile(r"[^\w\s']", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Lower-case and drop punctuation so pretrained and fine-tuned outputs score alike.

    OWSM emits cased, punctuated text while FLEURS's ``transcription`` column is
    lower-cased without punctuation; scoring both through the same normalizer
    keeps the WER comparison fair.
    """
    text = unicodedata.normalize("NFKC", str(text)).lower()
    text = _PUNCT_RE.sub(" ", text)
    return " ".join(text.split())


def best_text(model_output: Any) -> str:
    """Pick the text without special tokens from ``Speech2Text.__call__``'s result."""
    hyps = model_output[0] if isinstance(model_output, tuple) else model_output
    # each hypothesis is (text, tokens, token_ids, text_nospecial, hyp)
    return str(hyps[0][3])


def build_output(data, model_output, idx):
    """Build the dict the ``infer`` stage writes to ``<field>.scp``."""
    if isinstance(data, list):
        return [build_output(d, o, i) for d, o, i in zip(data, model_output, idx)]
    hyp = best_text(model_output)
    ref = str(data.get("text_ctc", ""))
    return {
        "utt_id": str(idx),
        "hyp": hyp,
        "ref": ref,
        "hyp_norm": normalize_text(hyp),
        "ref_norm": normalize_text(ref),
    }
