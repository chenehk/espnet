#!/bin/bash
# One-off CPU job before the F2 sweep: download OWSM v4 base into the HF cache and
# export token_list/bpe.model to data/pretrained/, so the GPU jobs only read them
# (prepare_pretrained skips when the assets exist) and do not race on the writes.
#   sbatch run_prep.sbatch      (from recipe_<name>/)
#SBATCH --account=bjdh-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=0:45:00
#SBATCH --job-name=owsm_prep
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"
export PYTHONPATH="$(pwd):${PYTHONPATH}"
cfg=exp/configs/prep
mkdir -p "$cfg"
sed -e "s/^fleurs_lang: .*/fleurs_lang: mt_mt/" -e "s/^owsm_lang: .*/owsm_lang: mlt/" \
    conf/training_partial.yaml > "$cfg/training_partial.yaml"
cat conf/partial/head.yaml >> "$cfg/training_partial.yaml"
python run.py --stages create_dataset prepare_pretrained --training_config "$cfg/training_partial.yaml"
python ../local/list_params.py
for v in conf/partial/*.yaml; do
    echo "== $v"
    python - "$v" <<'PY'
import re, sys, yaml
from espnet2.bin.s2t_inference import Speech2Text
pats = yaml.safe_load(open(sys.argv[1]))["trainable"]
m = Speech2Text.from_pretrained(model_tag="espnet/owsm_v4_base_102M", device="cpu").s2t_model
ps = list(m.named_parameters())
sel = [(n, p) for n, p in ps if any(re.search(r, n) for r in pats)]
print(f"selected {sum(p.numel() for _, p in sel):,} / {sum(p.numel() for _, p in ps):,} params in {len(sel)} tensors")
for r in pats:
    assert any(re.search(r, n) for n, _ in ps), f"no match: {r}"
PY
done
echo ALL_STAGES_OK
