#!/usr/bin/env bash
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
exec "${PYTHON:-python}" "$repo/test.py" "$@"
