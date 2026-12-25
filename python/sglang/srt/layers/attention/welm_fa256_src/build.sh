#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec python3 "$here/../../../../csrc/welm/build_extension.py" "$here/welm_fa256.cpp" welm_fa256 "${1:-$here/..}"
