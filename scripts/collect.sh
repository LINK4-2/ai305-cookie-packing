#!/usr/bin/env bash
# Example: bash scripts/collect.sh --workers 4 --devices 0
set -euo pipefail
source base14/env.sh "${AI305_GPU:-0}"
python base14/collect14.py "$@"
for arg in "$@"; do
    if [[ "$arg" = "--smoke" || "$arg" = "--help" || "$arg" = "-h" ]]; then
        exit 0
    fi
done
python base14/data14.py
python -m pytest -q base14/test_base14.py -k test_pool
