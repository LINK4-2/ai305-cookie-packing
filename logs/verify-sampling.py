import hashlib
import json
import runpy
from pathlib import Path

import numpy as np

import data14
from protocol14 import TASKS

original = runpy.run_path("logs/data14-original.py")["Mix14"]("act")
dataset = data14.Mix14("act")
d = dataset.data
assert len(dataset.manifest["episodes"]) == 448
assert sum(e["valid"] for e in dataset.manifest["episodes"]) == 48
val = original.sample(224, valid=True)
base = original.sample(22000 * 32)
task_ids = d["task_id"][base]
assert np.bincount(task_ids).tolist() == [88000, 88000] + [44000] * 12
report = {
    "validation_sha256": hashlib.sha256(val.astype("<i8").tobytes()).hexdigest(),
    "training_frames": int((~d["valid"]).sum()),
    "validation_frames": int(d["valid"].sum()),
    "modes": {},
}
for mode in ("uniform", "early160", "closure"):
    data14.ACT_SAMPLING = mode
    assert np.array_equal(val, dataset.sample(224, valid=True))
    anchors = dataset.sample(len(base))
    assert np.array_equal(task_ids, d["task_id"][anchors])
    assert not d["valid"][anchors].any()
    report["modes"][mode] = {}
    for i, task in enumerate(TASKS):
        positions = np.flatnonzero(task_ids == i)
        row = {}
        if task not in data14.GRASP_THRESHOLDS or mode == "uniform":
            assert np.array_equal(base[positions], anchors[positions])
        else:
            rng = np.random.default_rng(data14.SEED + 2000 + i)
            slots = rng.choice(positions, size=11000, replace=False)
            pool = np.flatnonzero((d["task_id"] == i) & ~d["valid"])
            targeted = dataset.targeted_pool(pool, task)
            assert np.array_equal(anchors[slots], rng.choice(targeted, size=11000))
            rest = np.setdiff1d(positions, slots)
            assert np.array_equal(base[rest], anchors[rest])
            row.update(targeted_draws=len(slots), in_window=int(np.isin(anchors[positions], targeted).sum()), candidate_frames=len(targeted))
        if task in data14.GRASP_THRESHOLDS or i < 2:
            row["early160"] = int(((anchors[positions] - d["start"][anchors[positions]]) < 160).sum())
            report["modes"][mode][task] = row
Path("logs/sampling-audit.json").write_text(json.dumps(report, indent=2))
print("SAMPLING_VERIFIED", json.dumps(report), flush=True)
