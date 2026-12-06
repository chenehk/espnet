#!/bin/bash
# Phase 0 "fix the metric": re-score existing decodes (B0 pretrained, F2) under each normalizer. CPU only.
#   sbatch run_rescore.sbatch      (from recipe_<name>/) -> exp/rescore_normalizers.tsv
#SBATCH --account=bjdh-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:45:00
#SBATCH --job-name=owsm_rescore
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
export OMP_NUM_THREADS=2
python tools/rescore.py --out exp/rescore_normalizers.tsv \
    ../recipe/exp/owsm_v4_base_fleurs_*/inference_pretrained/test \
    exp/owsm_v4_base_fleurs_*_partial_*/inference_ft/test
echo ALL_STAGES_OK
