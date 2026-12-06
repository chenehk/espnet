# Fine-tuning OWSM v4 on FLEURS with ESPnet3

ESPnet3 recipe behind the "ESPnet3 Tutorial: Fine-tuning OWSM on a custom
dataset" notebook (CMU 11-751/18-781). It fine-tunes
[OWSM v4 base](https://huggingface.co/espnet/owsm_v4_base_102M) on one
language of [FLEURS](https://huggingface.co/datasets/google/fleurs) and
compares the model before and after.

```text
hw7/
├── run.py                  # stage runner (python run.py --stages ... )
├── run.sbatch              # the whole pipeline as one GPU batch job
├── setup_env.sh, pixi.toml, pixi.lock   # the Python environment (section 1)
├── conf/
│   ├── training.yaml       # the experiment: data, model, optimizer, trainer
│   ├── inference.yaml      # decode the test set with the fine-tuned checkpoint
│   ├── inference_pretrained.yaml   # same, with the original OWSM weights
│   └── metrics.yaml        # WER / CER over the decoded test set
├── dataset/
│   ├── __init__.py         # exports Dataset / DatasetBuilder for ESPnet3
│   ├── config.yaml         # where FLEURS lives, split names, tsv columns
│   ├── builder.py          # locate and validate the FLEURS language on disk
│   └── dataset.py          # torch Dataset -> speech, text, text_prev, text_ctc
├── src/
│   ├── model.py            # OWSMFinetuneModel: wraps espnet2's S2T model
│   ├── system.py           # OWSMFinetuneSystem: BaseSystem + prepare_pretrained
│   ├── pretrained.py       # export token list / BPE model from the HF bundle
│   ├── inference.py        # load a checkpoint into Speech2Text, output_fn
│   └── compare_models.py   # pretrained vs fine-tuned on one utterance (Checkpoints 3-4)
```

## 1. Environment

The environment is a [pixi](https://pixi.sh) project (`pixi.toml`): Python 3.12,
ffmpeg, torch 2.11 and ESPnet pinned to the commit the tutorial was tested with
(it ships `espnet2`, `espnet3` and the `egs3` templates together). Build it once:

```bash
# 1. take your own copy of the recipe from the class-readable, code-only location
cp -r /work/hdd/bjdh/shared/hw7 $WORK/hw7 && cd $WORK/hw7

# 2. build the environment (10-15 min the first time; pixi.lock pins every package)
./setup_env.sh        # installs into /work/nvme/bjdh/$USER/python_env (override with ENV_ROOT)
pixi shell            # enters the environment (exit with `exit`); or prefix commands with `pixi run`
python -c "import espnet, espnet2, espnet3; print(espnet.__version__)"   # Checkpoint 1
```

Environments must live on `/work/nvme` (node-shared and fast): a venv on
`/work/hdd` makes `import torch` take tens of minutes, and node-local `/tmp`
is invisible to batch jobs. `setup_env.sh` takes care of that through pixi's
`detached-environments` setting and `PIXI_CACHE_DIR`. Inside `pixi shell` the
recipe directory is on `PYTHONPATH` (the `[activation]` block of `pixi.toml`).

On Delta, submit the GPU stages as a batch job with
`sbatch run.sbatch` (partitions `gpuA40x4,gpuA100x4`). The
`*-interactive` GPU partitions are for short `srun --pty` sessions only; do not
`sbatch` to them. Everything else runs on the login node.

## 2. Data

The English subset (`en_us`: 2602 train / 394 dev / 647 test utterances) is
shared for the whole class at

```text
/work/hdd/bjdh/shared/corpora/fleurs/data/en_us/{train,dev,test}.tsv
/work/hdd/bjdh/shared/corpora/fleurs/data/en_us/audio/{train,dev,test}/*.wav
```

`dataset/builder.py` looks for a language in `dataset_dir` from the config,
then `$FLEURS`, then that shared directory. Nothing is copied or converted:
`dataset/dataset.py` reads the tsv and wav files directly and returns the
four fields OWSM's preprocessor expects (`speech`, `text`, `text_prev`,
`text_ctc`).

## 3. Run

```bash
# Step 2-3: check the corpus, export OWSM's token list + BPE model to data/pretrained/
python run.py --stages create_dataset prepare_pretrained --training_config conf/training.yaml

# Step 5: utterance lengths for batching, then fine-tune (GPU)
python run.py --stages collect_stats --training_config conf/training.yaml
python run.py --stages train         --training_config conf/training.yaml
tensorboard --logdir exp/owsm_v4_base_fleurs_en_us/tensorboard               # Checkpoint 2

# Step 6: decode the test set and score, fine-tuned and pretrained
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference_pretrained.yaml --metrics_config conf/metrics.yaml

# Checkpoints 3-4: one utterance through both models
python src/compare_models.py --training_config conf/training.yaml               # test[0], in domain
python src/compare_models.py --training_config conf/training.yaml --audio me.wav --reference "..."   # your own recording
```

`python run.py --stages all ... --dry_run` lists the stages without running
them. Each stage writes `<stage>.log` next to its outputs; training writes
checkpoints (`last.ckpt` = final step, `epoch*_step*_valid.acc.ckpt` = best
validation accuracy) to `exp/<exp_tag>/`.

## 4. What to submit

The two files the `measure` stage writes, one per decoded model:

```text
exp/owsm_v4_base_fleurs_en_us/inference/metrics.json             # fine-tuned checkpoint
exp/owsm_v4_base_fleurs_en_us/inference_pretrained/metrics.json  # original OWSM weights
```

Each maps the metric (WER, CER) to its value on the `test` set, so the pair
shows what fine-tuning changed. `run.sbatch` produces both; with
`run.py` they come from the two `infer measure` commands in section 3.

## 5. Changing the experiment

Everything is in `conf/training.yaml`: copy it to `conf/training_<name>.yaml`
and pass that file instead. The config comments describe the knobs; the ones
the tutorial points at are `dataloader.train.iter_factory.batches`
(`type`, `batch_size`, `batch_bins`), `optimizer`, `scheduler`, and
`trainer.max_epochs` / `trainer.limit_train_batches`.

Related ESPnet3 docs:
[DataOrganizer](https://masao-someki.github.io/espnet_draft_home_page/espnet3/core/components/data-organizer.html),
[create dataset stage](https://masao-someki.github.io/espnet_draft_home_page/espnet3/stages/create-dataset.html),
[collect stats stage](https://masao-someki.github.io/espnet_draft_home_page/espnet3/stages/collect-stats.html),
[train stage](https://masao-someki.github.io/espnet_draft_home_page/espnet3/stages/train.html),
[training config](https://masao-someki.github.io/espnet_draft_home_page/espnet3/config/train_config.html).
