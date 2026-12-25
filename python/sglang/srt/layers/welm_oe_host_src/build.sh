#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec python3 "$here/../../../csrc/welm/build_extension.py" "$here/oe_host_gather.cpp" oe_host_gather "${1:-$here/..}"
