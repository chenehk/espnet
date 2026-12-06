#!/bin/bash
# Phase 0: pretrained OWSM v4 base on one MLS test set, greedy (target: arXiv 2506.00338 Table 6).
#   sbatch run_mls.sbatch <mls_name> <iso3>      e.g. sbatch run_mls.sbatch dutch nld   (resumes from hyp.tsv)
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --job-name=owsm_mls
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
export HF_HUB_OFFLINE=1   # model is already in the HF cache (run_prep.sbatch)
nvidia-smi -L
name=$1; iso=$2
python tools/decode_mls.py --mls_dir /work/hdd/bbjs/shared/corpora/mls/mls_${name} \
    --owsm_lang "$iso" --out_dir exp/mls_repro/$iso
echo ALL_STAGES_OK
