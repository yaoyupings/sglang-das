#!/usr/bin/env bash
set -euo pipefail
output=$(realpath -m "${1:-${WELM_FA8_MODDIR:?output directory}}")
cd "${WELM_FA_SOURCE:?set WELM_FA_SOURCE to the external FA checkout}"
export ROCM_PATH=${ROCM_PATH:-/opt/dtk}
python3 - "$output" <<'PY'
import sys
from pathlib import Path
from tools.build_welm_fp8_wheel import build

print(build(Path.cwd(), Path(sys.argv[1]).resolve(), 'gfx938', 3))
PY
