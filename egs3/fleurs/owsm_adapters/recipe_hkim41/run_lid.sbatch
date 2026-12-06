#!/bin/bash
# Phase 0/4: OWSM v4 base LID on FLEURS test for the given languages (target: 80.1%, arXiv 2506.00338 Table 5).
#   sbatch run_lid.sbatch <lang>...    -> exp/fleurs_lid/<lang>.tsv; summarize with tools/fleurs_lid.py --summarize
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --job-name=owsm_lid
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
export HF_HUB_OFFLINE=1   # model is already in the HF cache (run_prep.sbatch)
nvidia-smi -L
python tools/fleurs_lid.py --langs "$@" --out_dir exp/fleurs_lid
echo ALL_STAGES_OK
