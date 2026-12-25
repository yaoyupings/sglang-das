#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${1:?output directory}
mkdir -p "$root"
export WELM_SKINNY_FP8_LIB="$root/skinny.so"
export PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=0 PYTORCH_TUNABLEOP_FILENAME="$here/../../../welm_assets/gemm/tuned_r.csv"
export ROCBLAS_TENSILE_LIBPATH="${WELM_ASSETS_DIR:-/opt/welm}/rocblas"
flags=()
if [[ ${WELM_PREPACK:-0} == 1 ]]; then flags+=(-DWELM_PREPACK); fi
"${HIPCC:-/opt/dtk/bin/hipcc}" -O3 -shared -fPIC -std=c++17 --offload-arch=gfx938 -fno-gpu-rdc "${flags[@]}" "$here/../welm_skinny_fp8.hip" -o "$WELM_SKINNY_FP8_LIB" >"$root/build.log" 2>&1
device=0
children=()
for width in 2048 3084 3596 4108; do
    HIP_VISIBLE_DEVICES=$device python -u "$here/bench_welm_decode_project.py" "$width" >"$root/hip$width.log" 2>&1 &
    children+=("$!")
    device=$((device+1))
done
status=0
for child in "${children[@]}"; do wait "$child" || status=1; done
exit "$status"
