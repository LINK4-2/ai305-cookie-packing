# Source from the repository root with the physical GPU number.
source experiment/env.sh "$1"
export PYTHONPATH="$PWD/base14:$PYTHONPATH"
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
