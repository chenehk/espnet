#!/bin/bash
# Decode a FLEURS test set with unmodified OWSM v4 and score it:  sbatch run_pretrained.sbatch  (from recipe/)
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=1:00:00
#SBATCH --job-name=owsm_pt_eval
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="${HOME}/.pixi/bin:${PATH}"
# Teammates without pixi use the shared env directly.
if command -v pixi >/dev/null; then
    eval "$(pixi shell-hook --manifest-path ../pixi.toml)"
else
    export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
fi
export PYTHONPATH="$(pwd):${PYTHONPATH}"
nvidia-smi -L
python -c "import espnet2, torch; print(espnet2.__file__, torch.__version__, torch.cuda.is_available())"
python run.py --stages infer measure --training_config conf/training.yaml \
    --inference_config conf/inference_pretrained.yaml --metrics_config conf/metrics.yaml
echo ALL_STAGES_OK
