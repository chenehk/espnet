#!/bin/bash
# Extract the clean Common Voice 27 test clips (data/cv_clean/<locale>/clips.txt) from the
# CV 27 archives and convert them to FLEURS layout under data/cv_clean_fleurs/:
#   sbatch run_cv_clean_prep.sbatch ga-IE:ga_ie da:da_dk mn:mn_mn ar:ar_eg     (from recipe/)
#SBATCH --account=bjdh-delta-cpu
#SBATCH --partition=cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=2:00:00
#SBATCH --job-name=cv_clean_prep
#SBATCH --output=exp/slurm-%j.log
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
export PATH="/work/nvme/bjdh/sjin2/python_env/pixi_envs/owsm-adapter-15383480729668128169/envs/default/bin:${PATH}"

CV27=/work/hdd/bbjs/shared/corpora/common_voice_27_0
proj=$(cd .. && pwd)
for spec in "$@"; do
    IFS=: read -r loc lang <<<"$spec"
    archive=$(ls "$CV27/$loc"/*.tar.gz)
    release=$(ls "$CV27/$loc/metadata")
    mp3=$proj/data/cv_clean/$loc/mp3
    mkdir -p "$mp3"
    sed "s#^#$release/$loc/clips/#" "$proj/data/cv_clean/$loc/clips.txt" > "$mp3/members.txt"
    echo "=== $loc: extracting $(wc -l < "$mp3/members.txt") clips from $archive"
    tar -xzf "$archive" -C "$mp3" --strip-components=3 -T "$mp3/members.txt"
    python -I "$proj/local/cv_clean_to_fleurs.py" --locale "$loc" --fleurs_lang "$lang" --mp3_dir "$mp3"
    rm -rf "$mp3"
done
echo ALL_STAGES_OK
