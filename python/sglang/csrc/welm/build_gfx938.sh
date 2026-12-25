#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
here=$(cd "$(dirname "$0")" && pwd)
layers="$here/../../srt/layers"
output=$(realpath -m "${1:?new output directory}")
if [[ ! -f ${WELM_FA_SOURCE:?set WELM_FA_SOURCE to the external FA checkout}/tools/build_welm_fp8_wheel.py ]]; then
    echo "Missing FA build tool under $WELM_FA_SOURCE" >&2
    exit 1
fi
mkdir "$output"
unset WELM_PEER_SUM_LIB WELM_PREFILL_MOE_LIB WELM_PROJECTION_LIB WELM_SORT11_LIB
for target in sort11 prefill_moe projection peer_sum; do
    bash "$here/build_welm_$target.sh" "$output"
done
bash "$here/build_welm_arn_input.sh" "$output" --build-only
bash "$here/build_decode.sh" "$output"
python3 "$here/build_extension.py" "$here/pa_part_fp8/welm_pa_part.cpp" welm_pa_part "$output"
for folder in attention/welm_fa256_src welm_oe_host_src; do
    bash "$layers/$folder/build.sh" "$output"
done
python3 "$here/build_welm_fa_probe.py" "$output/hg" WELM_FA_OVERLAP_RESCALE WELM_FA_STREAM_PV=4
cp "$output/hg/flash_attn_hg_cuda.so" "$output/"
