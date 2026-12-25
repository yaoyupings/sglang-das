#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
library=${WELM_PREFILL_MOE_LIB:-${1:?output directory}/libwelm_moe.so}
mkdir -p "$(dirname "$library")"
"${HIPCC:-/opt/dtk/bin/hipcc}" -shared -fPIC -O3 -std=c++17 --offload-arch=gfx938 -fno-gpu-rdc \
    -o "$library.tmp.$$" "$here"/{welm_align11,welm_silu256}.hip
mv "$library.tmp.$$" "$library"
echo "Built $library"
