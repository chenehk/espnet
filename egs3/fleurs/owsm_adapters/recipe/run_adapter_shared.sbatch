#!/bin/bash
# A3: one adapter trained on several FLEURS languages mixed, then decoded on each language's test set:
#   sbatch run_adapter_shared.sbatch lora_qv_r8 ar_eg mt_mt ga_ie mn_mn da_dk      (from recipe/)
# Same epochs as the per-language runs, so each language is seen as often as there.
#SBATCH --account=bjdh-delta-gpu
#SBATCH --partition=gpuA40x4,gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --job-name=owsm_shared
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

variant=$1; shift
langs=("$@")
[ ${#langs[@]} -ge 2 ] || { echo "usage: run_adapter_shared.sbatch <adapter_id> <lang> <lang>..."; exit 1; }
vfile=conf/adapter/${variant}.yaml
[ -f "$vfile" ] || { echo "no $vfile"; exit 1; }
grep -q "^adapter_id: ${variant}\$" "$vfile" || { echo "$vfile must set adapter_id: $variant"; exit 1; }
grep -q "^lr: " "$vfile" || { echo "$vfile must set lr"; exit 1; }
group=shared$(IFS=-; echo "${langs[*]}" | sed 's/_[a-z]*//g')
tag=owsm_v4_base_fleurs_${group}_adapter_${variant}
cfg=exp/configs/${group}_adapter_${variant}
mkdir -p "$cfg"
cat conf/training_adapter.yaml "$vfile" > "$cfg/base.yaml"
python ../local/make_shared_config.py --base "$cfg/base.yaml" --out "$cfg/training_adapter.yaml" \
    --exp_tag "$tag" --langs "${langs[@]}"
cp conf/metrics.yaml "$cfg/metrics.yaml"
echo "=== shared ${langs[*]} adapter=$variant tag=$tag"
# create_dataset and prepare_pretrained rotate shared logs under data/; concurrent jobs race on the rename.
flock data/.prep.lock python run.py --stages create_dataset prepare_pretrained --training_config "$cfg/training_adapter.yaml"
python run.py --stages collect_stats train --training_config "$cfg/training_adapter.yaml"

for lang in "${langs[@]}"; do
    owsm=$(awk -F'\t' -v l="$lang" '$1==l{print $2}' ../data/fleurs/lang_map.tsv)
    sed -e "s/^fleurs_lang: .*/fleurs_lang: $lang/" -e "s/^owsm_lang: .*/owsm_lang: $owsm/" \
        -e "s#^inference_dir: .*#inference_dir: \${exp_dir}/inference_adapter_${lang}#" \
        conf/inference_adapter.yaml > "$cfg/inference_adapter_${lang}.yaml"
    cat "$vfile" >> "$cfg/inference_adapter_${lang}.yaml"
    if python run.py --stages infer measure --training_config "$cfg/training_adapter.yaml" \
        --inference_config "$cfg/inference_adapter_${lang}.yaml" --metrics_config "$cfg/metrics.yaml"; then
        echo "LANG_OK $lang"
    else
        echo "LANG_FAIL $lang"
    fi
done
echo ALL_STAGES_OK
