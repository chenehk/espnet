#!/bin/bash
# Decode + score FLEURS test with unmodified OWSM v4 for the given languages:
#   sbatch run_pretrained_lang.sbatch sw_ke cmn_hans_cn      (from recipe/)
# OWSM language tokens come from ../data/fleurs/lang_map.tsv.
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --job-name=owsm_pt_lang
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
LANG_MAP=../data/fleurs/lang_map.tsv

for lang in "$@"; do
    owsm=$(awk -F'\t' -v l="$lang" '$1==l{print $2}' "$LANG_MAP")
    [ -n "$owsm" ] || { echo "LANG_FAIL $lang (no OWSM token in $LANG_MAP)"; continue; }
    cfg=exp/configs/$lang
    mkdir -p "$cfg"
    for f in training inference_pretrained metrics; do
        sed -e "s/^fleurs_lang: .*/fleurs_lang: $lang/" -e "s/^owsm_lang: .*/owsm_lang: $owsm/" \
            conf/$f.yaml > "$cfg/$f.yaml"
    done
    echo "=== $lang <$owsm>"
    if python run.py --stages infer measure --training_config "$cfg/training.yaml" \
        --inference_config "$cfg/inference_pretrained.yaml" --metrics_config "$cfg/metrics.yaml"; then
        echo "LANG_OK $lang"
    else
        echo "LANG_FAIL $lang"
    fi
done
echo ALL_LANGS_DONE
