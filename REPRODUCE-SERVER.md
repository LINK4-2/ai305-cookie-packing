# Reproducing the ACT sampling experiments

The repository contains the source code, protocol, sampling audit, and result records. The trained checkpoints and expert RGB data remain external artifacts because the server copy contains about 27 GB of demonstration data and each ACT checkpoint is about 206 MB. GitHub's normal Git file limit is 100 MB. The external artifact inventory and SHA-256 values are in `server-artifacts-manifest.json`.

The original server artifact root was `/data/AI305/ai305group7/cookie-packing-base14`. The prepared expert data was stored at `/home/ai305/ai305group7/cookie-packing-base14-data` and exposed through `data/base14`.

## Reproduction

Use Python 3.12, the pinned simulator revision `2c36be484fe4f3eb5abc1c73c03597a887ef68fd`, CUDA, and EGL. Place the prepared data at `data/base14`, then run:

```bash
source base14/env.sh 0
python -m pytest -q base14/test_base14.py
python logs/verify-sampling.py

for mode in uniform early160 closure; do
  export BASE14_ACT_SAMPLING="$mode"
  export BASE14_RUN="act-sampling-$mode"
  python base14/train14.py act
  python base14/eval14.py act --workers 8
done
```

The expected matched evaluation totals are:

| sampler | full success | zero-cookie episodes | total final cookies |
|---|---:|---:|---:|
| uniform | 3/80 | 33/80 | 324 |
| early160 | 9/80 | 33/80 | 354 |
| closure | 5/80 | 30/80 | 426 |

The three runs share the same 80 task-seed pairs and protocol. The audit also checks that the 224 validation anchors are unchanged.
