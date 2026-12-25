#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
library=${WELM_PROJECTION_LIB:-${1:?output directory}/libprojection.so}
mkdir -p "$(dirname "$library")"
"${HIPCC:-/opt/dtk/bin/hipcc}" -shared -fPIC -O3 -std=c++17 --offload-arch=gfx938 -fno-gpu-rdc \
    -o "$library.tmp.$$" "$here"/welm_projection.hip -lhipblaslt
mv "$library.tmp.$$" "$library"
