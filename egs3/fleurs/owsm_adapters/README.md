# Adapters for Low-Resource Multilingual ASR with OWSM v4 — code

CMU 11-751 course project. Haeri Kim, Haoran Wang, Justin Ting Jiang, Sichen Jin.

- Report source (LaTeX, figures): https://github.com/chenehk/11751_Project_Wavlab
- Model: [espnet/owsm_v4_base_102M](https://huggingface.co/espnet/owsm_v4_base_102M)
- Data: [FLEURS](https://huggingface.co/datasets/google/fleurs) and Mozilla Common Voice 13 / 27
  (not included; Common Voice terms forbid re-hosting).

This package holds code, configs and result tables only. Checkpoints, decodes and logs (~150 GB) stay on
NCSA Delta.

## Layout

```text
pixi.toml, pixi.lock, setup_env.sh   Python env (Python 3.12, torch 2.11, ESPnet editable, loralib, peft, jiwer)
local/                               data prep and result collection
  link_fleurs.py, fleurs_lang_map.py   FLEURS on-disk layout, FLEURS code -> OWSM language token
  build_cv_clean.py, cv_clean_to_fleurs.py   clean Common Voice 27 test sets (clip/sentence/speaker not in CV 13)
  list_params.py                       parameter counts per module; test trainable/adapter regexes
  make_shared_config.py                config for the shared adapter (A3) over several languages
  collect_fleurs_results.py, collect_cv_results.py, finished_runs.sh
  phase5_analysis.py                   all report tables and figures from the experiment outputs
recipe/                              ESPnet3 recipe: pretrained eval, F1, A1-A3, forgetting, clean-CV decodes
  run.py                               stages: create_dataset prepare_pretrained collect_stats train infer measure
  src/model.py                         OWSMFinetuneModel (freezing for partial FT and adapters)
  src/adapters.py                      Houlsby adapters (ours) and LoRA (loralib) injected by module-name regex
  src/metrics.py                       WER, and CER without spaces for scripts without word spaces
  conf/adapter/*.yaml                  A1 Houlsby and A2 LoRA variants
  run_*.sbatch                         one Slurm job per experiment type (see below)
  exp/phase5/                          report tables (*.tsv, *_rows.tex), figures, transcript examples
  exp/fleurs_pretrained_results.tsv    pretrained WER on all 102 FLEURS languages
  exp/cv_clean_results.tsv             clean Common Voice WER per system
recipe_hkim41/                       F2 partial fine-tuning, reproduction, normalizer check, LID routing
  conf/partial/*.yaml                  F2 variants: enc2 enc3 dec dec2 xattn head (trainable-parameter regexes)
  tools/lid_route.py, fleurs_lid.py    LID routing simulation, FLEURS language-ID accuracy
  tools/decode_mls.py                  MLS reproduction of the OWSM v4 paper
  tools/rescore.py, textnorm.py        rescoring with the Whisper normalizer
  tools/owsm_train_hours.py            OWSM training hours per target language
  RESULTS.md, exp/*.tsv                results of the above
```

## Setup

This directory sits in an ESPnet branch based on commit `a4851823e`, the version we ran (later `master`
changed the ESPnet3 stage API). `pixi.toml` installs the enclosing ESPnet tree (`../../..`) editable;
ESPnet itself is unmodified.

```bash
git clone -b egs3/fleurs-owsm-adapters https://github.com/chenehk/espnet.git
cd espnet/egs3/fleurs/owsm_adapters
./setup_env.sh          # builds the pixi env; edit ENV_ROOT for your machine
```

The scripts expect `data/fleurs/` next to `recipe/`. Download FLEURS and lay it out as
`data/fleurs/data/<lang>/{train,dev,test}.tsv` plus
`audio/<split>/*.wav` (16 kHz) with `local/link_fleurs.py`; `local/fleurs_lang_map.py` writes
`data/fleurs/lang_map.tsv` (included).

Paths to be edited for another machine: the env `PATH` line and Slurm account/partition at the top of each
`run_*.sbatch`, `default_corpus_dir` in `recipe/dataset/config.yaml` (and `recipe_hkim41/dataset/config.yaml`), and the corpus paths in `local/link_fleurs.py`, `local/fleurs_lang_map.py`, `local/build_cv_clean.py` and
`recipe/run_cv_clean_prep.sbatch`.

## Running (from `recipe/`, or `recipe_hkim41/` for F2)

| Experiment | Command | Output |
|---|---|---|
| B0 pretrained | `sbatch run_pretrained_lang.sbatch ar_eg mt_mt` | `exp/owsm_v4_base_fleurs_<lang>/inference_pretrained/` |
| F1 full FT | `sbatch run_ft_lang.sbatch ga_ie` | `exp/owsm_v4_base_fleurs_<lang>_fullft/` |
| F2 partial FT | `sbatch run_partial_lang.sbatch ga_ie enc3` | `exp/owsm_v4_base_fleurs_<lang>_partial_<id>/` |
| A1/A2 adapter | `sbatch run_adapter_lang.sbatch ga_ie lora_all_r8` | `exp/owsm_v4_base_fleurs_<lang>_adapter_<id>/` |
| A3 shared adapter | `sbatch run_adapter_shared.sbatch houlsby_ffn_b64 ar_eg mt_mt ga_ie mn_mn da_dk` | `exp/owsm_v4_base_fleurs_shared<langs>_adapter_<id>/inference_adapter_<lang>/` |
| Forgetting (en/es/de) | `sbatch run_fgt_ft.sbatch ga_ie` | `exp/<run>/inference_fgt_<lang>/` |
| Clean-CV decode | `sbatch run_decode_cv.sbatch ga_ie exp/configs/ga_ie_fullft` | `exp/<run>/<inference>_cvclean/` |
| Tables and figures | `python ../local/phase5_analysis.py --out exp/phase5 --figs exp/phase5/figs` | `exp/phase5/` |

Each run trains 20 epochs on the FLEURS train split and decodes the test split greedily with the
average of the 3 best checkpoints by dev accuracy.
