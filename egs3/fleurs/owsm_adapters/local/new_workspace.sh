#!/bin/bash
# Make a personal copy of the recipe: bash local/new_workspace.sh <name>  ->  proj/recipe_<name>/
# Sits next to recipe/ so the scripts' ../data, ../local, ../pixi.toml paths still resolve.
# espnet/, data/, local/ and the env stay shared; exp/ starts empty.
set -euo pipefail
name=${1:?usage: new_workspace.sh <name>}
proj=$(cd "$(dirname "$0")/.." && pwd)
dst=$proj/recipe_$name
[ -e "$dst" ] && { echo "$dst already exists"; exit 1; }
rsync -a --exclude exp --exclude __pycache__ "$proj/recipe/" "$dst/"
mkdir -p "$dst/exp"
echo "created $dst (copied from recipe/ at $(date '+%F %T'))"
