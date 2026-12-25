#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?output directory}
mkdir -p "$root"
export WELM_ARN_SO="$root/libarn_aiter.so"
source_file="$here/../../srt/layers/welm_arn.hip"
"${HIPCC:-/opt/dtk/bin/hipcc}" -shared -fPIC -O3 -std=c++17 --offload-arch=gfx938 -fno-gpu-rdc -DNOFUSEMAX -DWELM_ARN_AITER \
    -o "$WELM_ARN_SO" "$source_file" > "$root/arn_aiter_build.log" 2>&1
if [[ ${2:-} == --build-only ]]; then exit 0; fi
timeout 180 torchrun --standalone --nproc-per-node=2 "$here/bench_welm_arn_input.py" > "$root/arn_aiter_test.log" 2>&1
sha256sum "$WELM_ARN_SO" > "$root/arn_aiter_verified.sha256"
