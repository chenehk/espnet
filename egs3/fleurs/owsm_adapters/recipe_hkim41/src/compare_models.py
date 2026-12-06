#!/usr/bin/env python3
"""Decode one utterance with the pretrained and the fine-tuned OWSM (tutorial Step 6).

In-domain check (Checkpoint 3): a FLEURS test utterance::

    python src/compare_models.py --training_config conf/training.yaml [--index 0]

Out-of-domain check (Checkpoint 4): your own recording::

    python src/compare_models.py --training_config conf/training.yaml \
        --audio my_recording.wav --reference "what i said"

The checkpoint defaults to ``${exp_dir}/last.ckpt`` of the training config.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

RECIPE_DIR = Path(__file__).resolve().parents[1]
if str(RECIPE_DIR) not in sys.path:
    sys.path.insert(0, str(RECIPE_DIR))

from espnet3.utils.config_utils import load_config_with_defaults  # noqa: E402

from dataset import Dataset as FLEURSDataset  # noqa: E402
from src.inference import best_text, load_speech2text  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training_config", type=Path, default=RECIPE_DIR / "conf" / "training.yaml")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Default: ${exp_dir}/last.ckpt")
    parser.add_argument("--split", default="test")
    parser.add_argument("--index", type=int, default=0, help="Utterance index within the split")
    parser.add_argument("--audio", type=Path, default=None, help="Decode this file instead of a FLEURS utterance")
    parser.add_argument("--reference", default="", help="Reference text for --audio")
    parser.add_argument("--beam_size", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def load_audio(path: Path, sampling_rate: int = 16000) -> np.ndarray:
    speech, rate = sf.read(str(path), dtype="float32")
    if speech.ndim > 1:
        speech = speech.mean(axis=1)
    if rate != sampling_rate:
        import librosa

        speech = librosa.resample(speech, orig_sr=rate, target_sr=sampling_rate)
    return np.asarray(speech, dtype=np.float32)


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_config_with_defaults(str(args.training_config))

    fleurs_lang = str(cfg.fleurs_lang)
    lang_sym = str(cfg.lang_sym)
    task_sym = str(cfg.task_sym)
    checkpoint = args.checkpoint or Path(cfg.exp_dir) / "last.ckpt"
    if not checkpoint.exists():
        raise FileNotFoundError(f"No checkpoint at {checkpoint}; run the train stage first or pass --checkpoint")

    if args.audio is not None:
        speech = load_audio(args.audio)
        reference = args.reference
        source = str(args.audio)
    else:
        dataset = FLEURSDataset(
            split=args.split,
            lang=fleurs_lang,
            lang_sym=lang_sym,
            task_sym=task_sym,
            corpus_dir=cfg.get("dataset_dir"),
        )
        item = dataset[args.index]
        speech, reference = item["speech"], item["text_ctc"]
        source = f"FLEURS {fleurs_lang}/{dataset.split}[{args.index}]"

    common = dict(
        model_tag=str(cfg.pretrained_model_tag),
        lang_sym=lang_sym,
        task_sym=task_sym,
        device=args.device,
        beam_size=args.beam_size,
    )
    pretrained = load_speech2text(**common)
    finetuned = load_speech2text(checkpoint=checkpoint, **common)

    print(f"SOURCE : {source}  (lang_sym={lang_sym})")
    print(f"CKPT   : {checkpoint}")
    print("PRED-PT: " + best_text(pretrained(speech)))
    print("PRED-FT: " + best_text(finetuned(speech)))
    print("REF    : " + reference)


if __name__ == "__main__":
    main()
