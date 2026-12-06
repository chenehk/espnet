#!/bin/bash
# Forgetting check (F2-fgt): decode high-resource FLEURS test sets with a fine-tuned F2 checkpoint.
#   sbatch run_fgt.sbatch <target_lang> <variant>     e.g. sbatch run_fgt.sbatch mt_mt enc3   (from recipe_<name>/)
# Uses the checkpoint of exp/owsm_v4_base_fleurs_<target_lang>_partial_<variant>/ and writes
# exp/.../inference_fgt_<eval_lang>/{test/,metrics.json} for each eval language below.
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=2:00:00
#SBATCH --job-name=owsm_fgt
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
nvidia-smi -L

lang=$1
variant=$2
cfg=exp/configs/${lang}_partial_${variant}
[ -f "$cfg/training_partial.yaml" ] || { echo "no $cfg/training_partial.yaml (train first)"; exit 1; }
for pair in en_us:eng es_419:spa de_de:deu; do
    el=${pair%%:*}; tok=${pair##*:}
    grep -q -P "^${el}\t${tok}$" ../data/fleurs/lang_map.tsv || { echo "lang_map mismatch for $el"; exit 1; }
    sed -e "s/^fleurs_lang: .*/fleurs_lang: $el/" -e "s/^owsm_lang: .*/owsm_lang: $tok/" \
        conf/inference_ft.yaml > "$cfg/inference_fgt_${el}.yaml"
    echo "=== ckpt ${lang}/${variant} -> decode $el <$tok>"
    python run.py --stages infer measure --training_config "$cfg/training_partial.yaml" \
        --inference_config "$cfg/inference_fgt_${el}.yaml" --metrics_config "$cfg/metrics.yaml"
done
echo ALL_STAGES_OK
