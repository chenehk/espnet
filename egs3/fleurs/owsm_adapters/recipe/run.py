#!/usr/bin/env python3
"""Run the ESPnet3 stages of the OWSM fine-tuning recipe (tutorial Step 5-6).

    python run.py --stages collect_stats train --training_config conf/training.yaml
    python run.py --stages infer measure --training_config conf/training.yaml \
        --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml

This is the notebook's "system = BaseSystem(cfg); run_stages(system, [...])"
block with the configs read from conf/*.yaml instead of a string. No template
defaults are merged underneath: what is in the YAML is the whole experiment.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `src` and `dataset`

from espnet3.utils.config_utils import load_config_with_defaults
from espnet3.utils.logging_utils import configure_logging
from espnet3.utils.run_utils import apply_training_experiment_context, resolve_loaded_configs
from espnet3.utils.stages_utils import parse_cli_and_stage_args, run_stages

from src.system import OWSMFinetuneSystem

STAGES = ["create_dataset", "prepare_pretrained", "collect_stats", "train", "infer", "measure"]


def load(path):
    return load_config_with_defaults(str(path), resolve=False) if path else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", nargs="+", choices=STAGES + ["all"], default=["all"])
    parser.add_argument("--training_config", type=Path)
    parser.add_argument("--inference_config", type=Path)
    parser.add_argument("--metrics_config", type=Path)
    parser.add_argument("--dry_run", action="store_true")
    args, stages = parse_cli_and_stage_args(parser, stages=STAGES)

    log = configure_logging()
    configs = dict(
        training_config=load(args.training_config),
        inference_config=load(args.inference_config),
        metrics_config=load(args.metrics_config),
    )
    # inference/metrics configs take exp_tag, exp_dir and inference_dir from the training one
    apply_training_experiment_context(**configs, publication_config=None, log=log)
    resolve_loaded_configs(*configs.values())

    system = OWSMFinetuneSystem(**configs)
    run_stages(system, stages, args=args, log=log)


if __name__ == "__main__":  # required: Dask workers re-import this module
    main()
