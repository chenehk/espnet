#!/bin/bash
# Phase 4 LID routing, simulated from existing decodes + exp/fleurs_lid. CPU only.
#   sbatch run_lid_route.sbatch      (from recipe_<name>/) -> exp/lid_route.tsv
#SBATCH --account=bjdh-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=0:45:00
#SBATCH --job-name=owsm_lidroute
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
export OMP_NUM_THREADS=2
shopt -s nullglob
dirs=()
for l in ar_eg mt_mt ga_ie mn_mn da_dk; do
  dirs+=(exp/owsm_v4_base_fleurs_${l}_partial_*/inference_ft
         ../recipe/exp/owsm_v4_base_fleurs_${l}_fullft/inference_ft
         ../recipe/exp/owsm_v4_base_fleurs_${l}_adapter_*/inference_adapter)
done
python tools/lid_route.py --out exp/lid_route.tsv "${dirs[@]}"
echo ALL_STAGES_OK
