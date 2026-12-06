#!/bin/bash
# Decode finished runs on a clean Common Voice test set (data/cv_clean_fleurs/data/cv_<lang>,
# built by run_cv_clean_prep.sbatch). Each argument is a run's config dir, from any
# workspace; its training and inference configs are reused with only the test set changed:
#   sbatch run_decode_cv.sbatch ga_ie exp/configs/ga_ie exp/configs/ga_ie_fullft \
#       ../recipe_hkim41/exp/configs/ga_ie_partial_enc2 exp/configs/sharedar-mt-ga-mn-da_adapter_houlsby_ffn_b64
# Results: exp/<exp_tag>/<inference config name>_cvclean/metrics.json, in this workspace
# (checkpoints are read from the workspace the config dir belongs to).
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --job-name=owsm_decode_cv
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
nvidia-smi -L || true

lang=$1
shift
cv_root=$(cd .. && pwd)/data/cv_clean_fleurs
[ -f "$cv_root/data/cv_${lang}/test.tsv" ] || { echo "no clean CV set for $lang under $cv_root"; exit 1; }

failed=0
for src in "$@"; do
    src=$(cd "$src" && pwd)
    src_recipe=$(cd "$src/../../.." && pwd)
    run=$(basename "$src")
    train=$(ls "$src"/training*.yaml 2>/dev/null | head -1 || true)
    # Config dirs can also hold other-language decodes (inference_fgt_<lang>.yaml).
    inf=$(ls "$src"/inference_adapter_"$lang".yaml 2>/dev/null \
        || ls "$src"/inference_{ft,adapter,pretrained}.yaml 2>/dev/null | head -1 || true)
    [ -f "$train" ] && [ -f "$inf" ] || { echo "RUN_FAIL $run: missing configs"; failed=1; continue; }
    stem=$(basename "$inf" .yaml)
    cfg=exp/configs/cvclean/${run}_${lang}
    mkdir -p "$cfg"
    cp "$train" "$cfg/"
    cp "$src/metrics.yaml" "$cfg/metrics.yaml"
    sed -e "s#^fleurs_lang: .*#fleurs_lang: cv_${lang}#" \
        -e "s#^dataset_dir:.*#dataset_dir: ${cv_root}#" \
        -e "s#^inference_dir:.*#inference_dir: \${exp_dir}/${stem}_cvclean#" \
        -e "s#^checkpoint: \${exp_dir}#checkpoint: ${src_recipe}/\${exp_dir}#" \
        "$inf" > "$cfg/$stem.yaml"
    echo "=== $run on cv_${lang} (checkpoint from $src_recipe)"
    if python run.py --stages infer measure --training_config "$cfg/$(basename "$train")" \
        --inference_config "$cfg/$stem.yaml" --metrics_config "$cfg/metrics.yaml"; then
        echo "RUN_OK $run"
    else
        echo "RUN_FAIL $run"
        failed=1
    fi
done
[ "$failed" = 0 ] && echo ALL_STAGES_OK
