#!/bin/bash
# Forgetting check for full fine-tuning (F1): decode en_us, es_419, de_de FLEURS test with
# exp/owsm_v4_base_fleurs_<lang>_fullft's checkpoint, into inference_fgt_<eval_lang>/.
#   sbatch run_fgt_ft.sbatch ga_ie [en_us es_419 de_de]   (default: all three)
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --job-name=owsm_fgt_ft
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
nvidia-smi -L || true

lang=$1
shift
only="$*"
cfg=exp/configs/${lang}_fullft
[ -f "$cfg/training_ft.yaml" ] || { echo "no $cfg/training_ft.yaml"; exit 1; }
failed=0
for pair in en_us:eng es_419:spa de_de:deu; do
    el=${pair%%:*}; tok=${pair##*:}
    [ -z "$only" ] || [[ " $only " == *" $el "* ]] || continue
    grep -q -P "^${el}\t${tok}$" ../data/fleurs/lang_map.tsv || { echo "lang_map mismatch for $el"; exit 1; }
    sed -e "s/^fleurs_lang: .*/fleurs_lang: $el/" -e "s/^owsm_lang: .*/owsm_lang: $tok/" \
        "$cfg/inference_ft.yaml" > "$cfg/inference_fgt_${el}.yaml"
    echo "=== ckpt ${lang}_fullft -> decode $el <$tok>"
    python run.py --stages infer measure --training_config "$cfg/training_ft.yaml" \
        --inference_config "$cfg/inference_fgt_${el}.yaml" --metrics_config "$cfg/metrics.yaml" \
        && echo "RUN_OK $el" || { echo "RUN_FAIL $el"; failed=1; }
done
[ "$failed" = 0 ] && echo ALL_STAGES_OK
