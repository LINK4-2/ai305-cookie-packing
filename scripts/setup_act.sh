#!/usr/bin/env bash
# Run at the repository root on Linux with Python 3.12 and curl.
set -euo pipefail
for tool in git python3.12 curl; do command -v "$tool" >/dev/null; done
sim=2c36be484fe4f3eb5abc1c73c03597a887ef68fd
mkdir -p code cache/torch/hub/checkpoints
if [[ ! -e code/a3 ]]; then
    git clone https://github.com/Eter0109/a3_dual_arm_sim.git code/a3
    git -C code/a3 checkout --detach "$sim"
fi
test "$(git -C code/a3 rev-parse HEAD)" = "$sim"
git -C code/a3 diff --quiet HEAD
if [[ ! -x .venv/bin/python ]]; then python3.12 -m venv .venv; fi
.venv/bin/python -m pip install --no-deps -r experiment/requirements.txt
encoder=cache/torch/hub/checkpoints/resnet18-f37072fd.pth
if [[ ! -f "$encoder" ]]; then
    curl -fL --proto '=https' --retry 4 https://download.pytorch.org/models/resnet18-f37072fd.pth -o "$encoder.part"
    echo "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  $encoder.part" | sha256sum -c
    mv "$encoder.part" "$encoder"
fi
echo "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec  $encoder" | sha256sum -c
source base14/env.sh 0
python -c 'from protocol14 import verify; print("Protocol SHA-256", verify())'
