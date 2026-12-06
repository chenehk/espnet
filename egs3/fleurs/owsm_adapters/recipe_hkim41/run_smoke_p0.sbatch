#!/bin/bash
# Smoke test for run_mls.sbatch / run_lid.sbatch: a few utterances each, outputs under exp/smoke_p0/.
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=0:30:00
#SBATCH --job-name=owsm_p0smoke
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
export HF_HUB_OFFLINE=1   # model is already in the HF cache (run_prep.sbatch)
nvidia-smi -L
python tools/decode_mls.py --mls_dir /work/hdd/bbjs/shared/corpora/mls/mls_english --owsm_lang eng \
    --out_dir exp/smoke_p0/mls_eng --limit 5
python tools/decode_mls.py --mls_dir /work/hdd/bbjs/shared/corpora/mls/mls_polish --owsm_lang pol \
    --out_dir exp/smoke_p0/mls_pol --limit 5
python tools/fleurs_lid.py --langs ar_eg ms_my --out_dir exp/smoke_p0/lid --limit 5
python tools/fleurs_lid.py --summarize --out_dir exp/smoke_p0/lid
echo ALL_STAGES_OK
