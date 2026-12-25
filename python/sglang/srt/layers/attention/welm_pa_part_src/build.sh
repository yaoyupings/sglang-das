#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec python3 "$here/../../../../csrc/welm/build_extension.py" "$here/welm_pa_part.cpp" welm_pa_part "${1:-$here/..}"
