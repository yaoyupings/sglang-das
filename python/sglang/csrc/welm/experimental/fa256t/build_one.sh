#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
[[ ${1:-} =~ ^[0-9]+$ ]] || exit 2
exec python3 "$here/../../build_extension.py" "$here/c$1.cpp" "welm_fa256_c$1" "${2:?output directory}"
