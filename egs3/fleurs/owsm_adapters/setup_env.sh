#!/bin/bash
# Build the pixi environment on /work/nvme (envs on /work/hdd import torch very slowly).
set -euo pipefail
PROJ_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_ROOT=${ENV_ROOT:-/work/nvme/bjdh/${USER}/python_env}
export PIXI_CACHE_DIR=${PIXI_CACHE_DIR:-${ENV_ROOT}/pixi_cache}
export PATH="${HOME}/.pixi/bin:${PATH}"
mkdir -p "${ENV_ROOT}/pixi_envs" "${PIXI_CACHE_DIR}"
cd "${PROJ_DIR}"
pixi config set --local detached-environments "${ENV_ROOT}/pixi_envs"
pixi install
