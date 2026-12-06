"""Model wrapper that hands a pretrained OWSM checkpoint to ESPnet3's trainer.

ESPnet3 trains any ``nn.Module`` whose ``forward(**batch)`` returns
``(loss, stats, weight)``; ESPnet2's S2T model already does, so the wrapper only
has to build it from the published checkpoint. ``collect_feats`` is what the
``collect_stats`` stage calls to measure input/output lengths.
"""

from __future__ import annotations

import logging
import re

import torch.nn as nn

from espnet2.bin.s2t_inference import Speech2Text

from src.adapters import ADAPTER_PARAM_PATTERNS, add_adapters


class OWSMFinetuneModel(nn.Module):
    """OWSM (``espnet2.s2t``) model initialised from a Hugging Face model tag.

    Args:
        model_tag: Published model, e.g. ``espnet/owsm_v4_base_102M``.
        lang_sym: Default language token used by the inference wrapper.
        device: Where to build the model. Keep ``cpu``: Lightning moves the
            module to the training device itself.
        trainable: Regexes searched in parameter names relative to the S2T
            model (e.g. ``encoder\\.encoders\\.[45]\\.``); everything else is
            frozen. ``None`` trains all parameters. See ``local/list_params.py``.
        adapter: Adapter config (see ``src/adapters.py``). When set, only the
            adapter parameters train, plus anything matched by ``trainable``.
    """

    def __init__(
        self,
        *,
        model_tag: str,
        lang_sym: str,
        device: str = "cpu",
        trainable: list[str] | None = None,
        adapter: dict | None = None,
    ) -> None:
        super().__init__()
        s2t = Speech2Text.from_pretrained(
            model_tag=model_tag,
            lang_sym=lang_sym,
            device=str(device),
        )
        self.s2t_model = s2t.s2t_model
        if adapter:
            adapted = add_adapters(self.s2t_model, adapter)
            logging.warning("adapter %s on %d modules", adapter["type"], len(adapted))
            trainable = ADAPTER_PARAM_PATTERNS[adapter["type"]] + list(trainable or [])
        if trainable is not None:
            self._freeze_except(list(trainable))

    def _freeze_except(self, patterns: list[str]) -> None:
        regexes = [re.compile(p) for p in patterns]
        hits = {p: 0 for p in patterns}
        n_train = n_total = 0
        for name, param in self.s2t_model.named_parameters():
            matched = [r.pattern for r in regexes if r.search(name)]
            for m in matched:
                hits[m] += 1
            param.requires_grad = bool(matched)
            n_total += param.numel()
            n_train += param.numel() if matched else 0
        unused = [p for p, n in hits.items() if n == 0]
        if unused:
            raise ValueError(f"trainable patterns matched no parameter: {unused}")
        logging.warning(
            "partial FT: training %s / %s params (%.2f%%)",
            f"{n_train:,}", f"{n_total:,}", 100 * n_train / n_total,
        )

    def forward(self, **batch):
        return self.s2t_model(**batch)

    def collect_feats(self, **batch):
        return self.s2t_model.collect_feats(**batch)
