"""Recipe-local System: BaseSystem plus a ``prepare_pretrained`` stage.

Fine-tuning starts from a published checkpoint instead of a tokenizer trained
on the corpus, so the stock ``train_tokenizer`` stage of ``ASRSystem`` does not
apply. ``prepare_pretrained`` takes its place: it fetches the OWSM bundle and
exports the token list / BPE model that the preprocessor in
conf/training.yaml points at.
"""

from __future__ import annotations

import logging
from pathlib import Path

from omegaconf import DictConfig

from espnet3.systems.base.system import BaseSystem

from .pretrained import export_tokenizer_assets, tokenizer_assets_exist

logger = logging.getLogger(__name__)


class OWSMFinetuneSystem(BaseSystem):
    """ESPnet3 system for fine-tuning OWSM on FLEURS.

    Stages, in order: ``create_dataset`` -> ``prepare_pretrained`` ->
    ``collect_stats`` -> ``train`` -> ``infer`` -> ``measure``.

    Additional stage log path:
        | Stage              | Path reference                  |
        |---                 |---                              |
        | prepare_pretrained | training_config.pretrained_dir  |
    """

    def __init__(
        self,
        training_config: DictConfig | None = None,
        inference_config: DictConfig | None = None,
        metrics_config: DictConfig | None = None,
        publication_config: DictConfig | None = None,
        stage_log_mapping: dict | None = None,
        demo_config: DictConfig | None = None,
    ) -> None:
        super().__init__(
            training_config=training_config,
            inference_config=inference_config,
            metrics_config=metrics_config,
            publication_config=publication_config,
            stage_log_mapping={
                "prepare_pretrained": "training_config.pretrained_dir",
                **(stage_log_mapping or {}),
            },
            demo_config=demo_config,
        )

    def prepare_pretrained(self, *args, **kwargs):
        """Export the pretrained model's token list and BPE model."""
        self._reject_stage_args("prepare_pretrained", args, kwargs)
        config = self._get_required_config(
            self.training_config,
            "prepare_pretrained",
            "training_config.prepare_pretrained (model_tag, output_dir) must be set.",
        )
        output_dir = Path(config.output_dir)
        if tokenizer_assets_exist(output_dir):
            logger.info("Tokenizer assets already in %s; skipping.", output_dir)
            return
        export_tokenizer_assets(model_tag=str(config.model_tag), output_dir=output_dir)
