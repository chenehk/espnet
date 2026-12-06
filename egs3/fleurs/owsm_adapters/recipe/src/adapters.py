"""Adapters for OWSM's S2T model, shared by training (src/model.py) and decoding
(src/inference.py) so both build the same module tree before loading weights.

Config (``adapter:`` in conf/adapter/<id>.yaml)::

    type: houlsby | lora
    targets: [regex, ...]   # searched in names from `python ../local/list_params.py --modules`
    bottleneck: 64          # houlsby
    rank: 8                 # lora
    alpha: 16               # lora
    dropout: 0.0            # lora

espnet2's ``create_houlsby_adapter`` only supports S3PRL wav2vec2 frontends, so
Houlsby is implemented here. LoRA uses loralib like espnet2's
``create_lora_adapter``, but with ``merge_weights=False``: loralib otherwise adds
B@A into the base weight whenever the module enters eval mode, so a checkpoint
saved during validation would hold merged weights and decoding would add the
adapter twice.
"""

from __future__ import annotations

import re
from collections.abc import Mapping

import loralib as lora
import torch
import torch.nn as nn

# Parameter names created by add_adapters, per type; everything else stays frozen.
ADAPTER_PARAM_PATTERNS = {"houlsby": [r"\.adapter\."], "lora": [r"\.lora_[AB]$"]}


class HoulsbyAdapter(nn.Module):
    """x + up(gelu(down(x))); ``up`` starts at zero so the model starts unchanged."""

    def __init__(self, dim: int, bottleneck: int) -> None:
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(x)))


class WithHoulsby(nn.Module):
    """Applies a Houlsby adapter to a sublayer's output, before its residual add."""

    def __init__(self, inner: nn.Module, dim: int, bottleneck: int) -> None:
        super().__init__()
        self.inner = inner
        self.adapter = HoulsbyAdapter(dim, bottleneck)

    def forward(self, *args, **kwargs):
        out = self.inner(*args, **kwargs)
        if not isinstance(out, torch.Tensor):
            raise TypeError(
                f"Houlsby target {type(self.inner).__name__} returned "
                f"{type(out).__name__}; wrap a sublayer that returns a tensor"
            )
        return self.adapter(out)


def _output_dim(module: nn.Module) -> int:
    linears = [m for m in module.modules() if isinstance(m, nn.Linear)]
    if not linears:
        raise ValueError(f"cannot infer output size of {type(module).__name__}")
    return linears[-1].out_features


def _set_submodule(root: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent_name) if parent_name else root, child, new)


def add_adapters(model: nn.Module, cfg: Mapping | None) -> list[str]:
    """Insert adapters in place; returns the names of the adapted modules."""
    if not cfg:
        return []
    kind = cfg["type"]
    regexes = [re.compile(t) for t in cfg["targets"]]
    names = [n for n, _ in model.named_modules() if n and any(r.search(n) for r in regexes)]
    unused = [r.pattern for r in regexes if not any(r.search(n) for n in names)]
    if unused:
        raise ValueError(f"adapter targets matched no module: {unused}")
    nested = [n for n in names if any(n.startswith(p + ".") for p in names)]
    if nested:
        raise ValueError(f"adapter targets match nested modules (anchor with $): {nested[:3]}")

    for name in names:
        old = model.get_submodule(name)
        if kind == "houlsby":
            new = WithHoulsby(old, _output_dim(old), int(cfg["bottleneck"]))
        elif kind == "lora":
            if not isinstance(old, nn.Linear):
                raise ValueError(f"LoRA target {name} is {type(old).__name__}, not Linear")
            new = lora.Linear(
                old.in_features,
                old.out_features,
                r=int(cfg["rank"]),
                lora_alpha=int(cfg.get("alpha", cfg["rank"])),
                lora_dropout=float(cfg.get("dropout", 0.0)),
                merge_weights=False,
                bias=old.bias is not None,
            )
            new.weight = old.weight
            new.bias = old.bias
        else:
            raise ValueError(f"unknown adapter type {kind!r}")
        _set_submodule(model, name, new.to(next(old.parameters()).device))
    return names
