#!/bin/bash
# Adapter fine-tuning (A1–A3) of OWSM v4 base on one FLEURS language, then decode + score test:
#   sbatch run_adapter_lang.sbatch mt_mt lora_qv_r8      (variant = conf/adapter/lora_qv_r8.yaml; from recipe/)
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --job-name=owsm_adapter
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

lang=$1
variant=$2
vfile=conf/adapter/${variant}.yaml
[ -f "$vfile" ] || { echo "no $vfile"; exit 1; }
grep -q "^adapter_id: ${variant}\$" "$vfile" || { echo "$vfile must set adapter_id: $variant"; exit 1; }
grep -q "^lr: " "$vfile" || { echo "$vfile must set lr"; exit 1; }
owsm=$(awk -F'\t' -v l="$lang" '$1==l{print $2}' ../data/fleurs/lang_map.tsv)
[ -n "$owsm" ] || { echo "no OWSM token for $lang"; exit 1; }
cfg=exp/configs/${lang}_adapter_${variant}
mkdir -p "$cfg"
for f in training_adapter inference_adapter metrics; do
    sed -e "s/^fleurs_lang: .*/fleurs_lang: $lang/" -e "s/^owsm_lang: .*/owsm_lang: $owsm/" \
        conf/$f.yaml > "$cfg/$f.yaml"
done
for f in training_adapter inference_adapter; do cat "$vfile" >> "$cfg/$f.yaml"; done
echo "=== $lang <$owsm> adapter=$variant"
# create_dataset and prepare_pretrained rotate shared logs under data/; concurrent jobs race on the rename.
flock data/.prep.lock python run.py --stages create_dataset prepare_pretrained --training_config "$cfg/training_adapter.yaml"
python run.py --stages collect_stats train --training_config "$cfg/training_adapter.yaml"
python run.py --stages infer measure --training_config "$cfg/training_adapter.yaml" \
    --inference_config "$cfg/inference_adapter.yaml" --metrics_config "$cfg/metrics.yaml"
echo ALL_STAGES_OK
