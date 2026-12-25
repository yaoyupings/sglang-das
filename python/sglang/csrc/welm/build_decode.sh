#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
layers="$here/../../srt/layers"
output=${1:?output directory}
mkdir -p "$output"
common=(-shared -fPIC -O3 -std=c++17 --offload-arch=gfx938 -fno-gpu-rdc)
full=(-DWELM_PIPELINE_KEYS -DWELM_REDUCE_GROUP=8 -DWELM_DENSE_KV -DWELM_PAGE_AHEAD
      -DWELM_SINGLE_LDS -DWELM_PEEL_REDUCE -DWELM_ROW_MAX_VECTOR)
compile() {
    local target=$1
    shift
    "${HIPCC:-/opt/dtk/bin/hipcc}" "${common[@]}" "$@" -o "$output/$target.so" "$layers/welm_hip_dec.hip"
}
compile decode_full "${full[@]}"
compile decode_swa "${full[@]}" -DWELM_LANE_SUM
compile decode_prefix
compile libwelm_hip_dec --offload-arch=gfx936
"${HIPCC:-/opt/dtk/bin/hipcc}" "${common[@]}" --offload-arch=gfx936 -o "$output/libwelm_arn.so" "$layers/welm_arn.hip"
