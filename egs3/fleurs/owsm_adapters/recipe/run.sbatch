#!/bin/bash
# Whole pipeline on one GPU node:  sbatch run.sbatch   (from the recipe dir)
# Log: exp/slurm-<jobid>.log. Needs ./setup_env.sh done once beforehand.
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --job-name=hw7_owsm
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="${HOME}/.pixi/bin:${PATH}"
eval "$(pixi shell-hook)"      # same as `pixi shell`, for a non-interactive job
nvidia-smi -L
python run.py --stages create_dataset prepare_pretrained collect_stats train --training_config conf/training.yaml
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference.yaml --metrics_config conf/metrics.yaml
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference_pretrained.yaml --metrics_config conf/metrics.yaml
python src/compare_models.py --training_config conf/training.yaml
echo ALL_STAGES_OK
