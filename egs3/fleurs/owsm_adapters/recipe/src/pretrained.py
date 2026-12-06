"""Export the tokenizer assets of a published OWSM model into the recipe.

The S2T preprocessor needs the token list and the SentencePiece model the
checkpoint was trained with. Both ship inside the Hugging Face model bundle,
at paths that differ per machine (they live in the HF cache), so the
``prepare_pretrained`` stage copies them to ``${pretrained_dir}`` where
conf/training.yaml can refer to them.
"""

from __future__ import annotations

import logging
import os
import shutil
import socket
from pathlib import Path

from espnet2.bin.s2t_inference import Speech2Text

logger = logging.getLogger(__name__)

TOKEN_LIST_NAME = "token_list.txt"
BPEMODEL_NAME = "bpe.model"


def tokenizer_assets_exist(output_dir: str | Path) -> bool:
    """Cheap check used to skip the stage when it already ran."""
    output_dir = Path(output_dir)
    return (output_dir / TOKEN_LIST_NAME).is_file() and (output_dir / BPEMODEL_NAME).is_file()


def export_tokenizer_assets(model_tag: str, output_dir: str | Path) -> dict[str, Path]:
    """Download ``model_tag`` and write its token list and BPE model to ``output_dir``.

    Returns:
        Mapping with the written ``token_list`` and ``bpemodel`` paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading %s to read its tokenizer", model_tag)
    s2t = Speech2Text.from_pretrained(model_tag=model_tag, device="cpu")

    # Per-process temp names: jobs that start together export into the same dir.
    token_list_path = output_dir / TOKEN_LIST_NAME
    tmp = token_list_path.with_suffix(f".tmp.{socket.gethostname()}.{os.getpid()}")
    tmp.write_text("\n".join(s2t.converter.token_list) + "\n", encoding="utf-8")
    tmp.replace(token_list_path)

    bpemodel_path = output_dir / BPEMODEL_NAME
    tmp = bpemodel_path.with_suffix(f".tmp.{socket.gethostname()}.{os.getpid()}")
    shutil.copyfile(s2t.tokenizer.model, tmp)
    tmp.replace(bpemodel_path)

    (output_dir / "model_tag.txt").write_text(f"{model_tag}\n", encoding="utf-8")
    logger.info(
        "Wrote %s (%d tokens) and %s", token_list_path, len(s2t.converter.token_list), bpemodel_path
    )
    return {"token_list": token_list_path, "bpemodel": bpemodel_path}
