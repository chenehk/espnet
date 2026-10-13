#!/usr/bin/env bash
# One Slurm array task of local/yodas3.sh: run its share of a todo list.
# Items that finished meanwhile are skipped; a failed item does not stop the
# others, but makes the task exit non-zero.
set -uo pipefail

name=$1 todo=$2 per_task=$3 work_dir=$4
lid176=$5 glotlid=$6 speechbrain_dir=$7

command -v ffmpeg > /dev/null || { echo "ffmpeg is not on PATH"; exit 1; }
first=$(( SLURM_ARRAY_TASK_ID * per_task + 1 ))
failed=0
while IFS=$'\t' read -r lang shard; do
    echo "=== ${name} ${lang} ${shard} $(date '+%Y-%m-%dT%H:%M:%S')"
    case ${name} in
        pass1)
            [ -e "${work_dir}/pass1/${lang}/${shard}/DONE" ] && continue
            python local/yodas3_stream.py --lang "${lang}" --shard "${shard}" \
                --out_dir "${work_dir}/pass1/${lang}/${shard}" \
                --lid176 "${lid176}" --glotlid "${glotlid}" \
                --speechbrain_dir "${speechbrain_dir}"
            ;;
        filter)
            [ -e "${work_dir}/filtered/${lang}/summary.json" ] && continue
            python local/yodas3_filter.py --lang "${lang}" \
                --pass1_dir "${work_dir}/pass1/${lang}" \
                --out_dir "${work_dir}/filtered/${lang}"
            ;;
        pass2)
            [ -e "${work_dir}/audio/${lang}/${shard}/DONE" ] && continue
            python local/yodas3_extract.py --lang "${lang}" --shard "${shard}" \
                --kept "${work_dir}/filtered/${lang}/${shard}.jsonl.gz" \
                --audio_dir "${work_dir}/audio/${lang}/${shard}" \
                --rows_out "${work_dir}/rows/${lang}/${shard}.jsonl.gz"
            ;;
    esac || { echo "=== FAILED ${name} ${lang} ${shard}"; failed=$((failed + 1)); }
done < <(sed -n "${first},$(( first + per_task - 1 ))p" "${todo}")
exit $(( failed > 0 ))
