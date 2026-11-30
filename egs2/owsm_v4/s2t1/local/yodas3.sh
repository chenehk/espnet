#!/usr/bin/env bash
# Clean YODAS v3 as OWSM v4 cleaned YODAS2, as Slurm array jobs.
#
#   stage 1  list the shards of every language with an OWSM token
#   stage 2  pass 1 (GPU): stream each shard, align, LID   -> pass1/
#   stage 3  filters (CPU), one task per language          -> filtered/
#   stage 4  pass 2 (CPU): write the kept audio as Opus    -> audio/, rows/
#   stage 5  progress per language
#
# Stages 2-4 submit jobs and return. Run the next stage once they finish;
# rerunning a stage submits only what has no DONE yet, which resumes it.
# The jobs inherit this shell's environment: activate the Python env, put
# ffmpeg on PATH and export HF_TOKEN before running.
set -euo pipefail

log() {
    local fname=${BASH_SOURCE[1]##*/}
    echo -e "$(date '+%Y-%m-%dT%H:%M:%S') (${fname}:${BASH_LINENO[0]}:${FUNCNAME[1]}) $*"
}

stage=1
stop_stage=5
work_dir=          # output root
source=yodas3      # yodas3, or yodas2
subsets=manual     # yodas2 only: manual, auto, or manual,auto
langs=             # e.g. "en,yue"; every language with an OWSM token if empty
lid176=            # fastText lid.176.bin
glotlid=           # GlotLID model.bin
gpu_sbatch_opts="--gpus-per-node=1 -c 16 --mem=120G"
cpu_sbatch_opts="-c 32 --mem=64G"
pass1_shards_per_task=4
pass1_time=08:00:00
filter_time=12:00:00
pass2_shards_per_task=6
pass2_time=04:00:00
pass2_workers=16   # decoding threads per task; each holds a whole recording in memory
max_running=50

. utils/parse_options.sh || exit 1

if [ -z "${work_dir}" ]; then
    log "--work_dir is required"
    exit 1
fi
mkdir -p "${work_dir}/logs" "${work_dir}/todo"
work_dir=$(cd "${work_dir}" && pwd)

# submit <stage> <items per task> <time> <sbatch options>
submit() {
    local name=$1 per_task=$2 time=$3 opts=$4
    local todo="${work_dir}/todo/${name}.$(date +%Y%m%d%H%M%S).txt"
    python local/yodas3_manifest.py todo --work_dir "${work_dir}" --stage "${name}" > "${todo}"
    local n
    n=$(wc -l < "${todo}")
    if [ "${n}" -eq 0 ]; then
        log "${name}: nothing to submit"
        return
    fi
    local tasks=$(( (n + per_task - 1) / per_task ))
    # shellcheck disable=SC2086
    sbatch --parsable -J "yodas3-${name}" ${opts} -t "${time}" \
        --array="0-$((tasks - 1))%${max_running}" \
        -o "${work_dir}/logs/${name}.%A_%a.log" \
        local/yodas3_task.sh "${name}" "${todo}" "${per_task}" "${work_dir}" \
        "${lid176}" "${glotlid}" "${source}" "${pass2_workers}"
    log "${name}: ${n} items in ${tasks} array tasks, listed in ${todo}"
}

if [ ${stage} -le 1 ] && [ ${stop_stage} -ge 1 ]; then
    log "Stage 1: list the shards"
    python local/yodas3_manifest.py list --work_dir "${work_dir}" \
        --source "${source}" --subsets "${subsets}" ${langs:+--langs "${langs}"}
fi

if [ ${stage} -le 2 ] && [ ${stop_stage} -ge 2 ]; then
    log "Stage 2: submit pass 1"
    for f in "${lid176}" "${glotlid}"; do
        [ -f "${f}" ] || { log "missing LID model: '${f}'"; exit 1; }
    done
    submit pass1 "${pass1_shards_per_task}" "${pass1_time}" "${gpu_sbatch_opts}"
fi

if [ ${stage} -le 3 ] && [ ${stop_stage} -ge 3 ]; then
    log "Stage 3: submit the filters"
    submit filter 1 "${filter_time}" "${cpu_sbatch_opts}"
fi

if [ ${stage} -le 4 ] && [ ${stop_stage} -ge 4 ]; then
    log "Stage 4: submit pass 2"
    submit pass2 "${pass2_shards_per_task}" "${pass2_time}" "${cpu_sbatch_opts}"
fi

if [ ${stage} -le 5 ] && [ ${stop_stage} -ge 5 ]; then
    python local/yodas3_manifest.py status --work_dir "${work_dir}"
fi
