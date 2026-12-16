# Source from the experiment root, passing the physical card index.
set -eo pipefail
umask 077
export PYTHONPATH="$PWD/experiment:$PWD/code/a3/src:$PWD/code/rdt"
export CUDA_VISIBLE_DEVICES="${1:?GPU index}" MUJOCO_EGL_DEVICE_ID="$1" MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export TORCH_HOME="$PWD/cache/torch" HF_HOME="$PWD/cache/hf" HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1 PATH="$PWD/.venv/bin:$PATH"
