#!/bin/bash
# Print the config dirs of finished runs for one FLEURS language, for run_decode_cv.sbatch:
# pretrained, full FT, adapters, shared adapters (this recipe) and partial FT (recipe_hkim41).
# A run counts as finished when its FLEURS test metrics.json exists.  Run from recipe/.
#   bash ../local/finished_runs.sh ga_ie
lang=$1
e=exp
echo "$e/configs/$lang"
[ -f "$e/owsm_v4_base_fleurs_${lang}_fullft/inference_ft/metrics.json" ] && echo "$e/configs/${lang}_fullft"
for d in "$e"/configs/"${lang}"_adapter_*; do
    v=${d##*/configs/}
    [ -f "$e/owsm_v4_base_fleurs_$v/inference_adapter/metrics.json" ] && echo "$d"
done
for d in "$e"/configs/shared*_adapter_*; do
    v=${d##*/configs/}
    [ -f "$e/owsm_v4_base_fleurs_$v/inference_adapter_$lang/metrics.json" ] && echo "$d"
done
h=../recipe_hkim41/exp
for d in "$h"/configs/"${lang}"_partial_*; do
    v=${d##*/configs/}
    [ -f "$h/owsm_v4_base_fleurs_$v/inference_ft/metrics.json" ] && echo "$d"
done
true
