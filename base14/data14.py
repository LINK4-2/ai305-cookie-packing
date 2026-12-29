"""One joint training pool, episode splits, aligned camera and action chunks."""

import json
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from protocol14 import DATA, PLAN, TASKS, digest, verify, write

SEED = 3051407
HORIZON = dict(act=50, dp=16, pi05=50, rdt=64)
HISTORY = dict(act=1, dp=2, pi05=1, rdt=2)
EXEC = 8
ACT_SAMPLING = os.getenv("BASE14_ACT_SAMPLING", "uniform")
if ACT_SAMPLING not in ("uniform", "early160", "closure", "early160_2x5"):
    raise ValueError(f"Unknown ACT sampling mode: {ACT_SAMPLING}")
GRASP_THRESHOLDS = {
    "sparse-exact-ten": 0.5,
    "2x10-sparse-exact-twenty": 0.75,
    "partial-gaps": 0.75,
    "2x10-partial-gaps": 0.75,
}


def closure_frames(grip, threshold):
    return np.flatnonzero((grip[:-1] >= threshold) & (grip[1:] < threshold)) + 1


def stats(x):
    x = x.astype(np.float64)
    arrays = dict(
        mean=x.mean(0),
        std=x.std(0),
        min=x.min(0),
        max=x.max(0),
        q01=np.quantile(x, 0.01, axis=0),
        q99=np.quantile(x, 0.99, axis=0),
    )
    assert np.all(arrays["std"] > 1e-7) and np.all(arrays["q99"] > arrays["q01"])
    return {k: v.tolist() for k, v in arrays.items()}


def decode(buffer):
    img = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if img is None or img.shape != (768, 256, 3):
        raise ValueError("Damaged multi-view frame")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).reshape(3, 256, 256, 3)


def prepare():
    contract = verify()
    rng = np.random.default_rng(SEED)
    episodes, signals, offsets, seen = [], [], [], set()
    start = 0
    for t, task in enumerate(TASKS):
        good = []
        for path in sorted((DATA / "expert" / task).glob("*/episode.json")):
            row = json.loads(path.read_text())
            assert task == row["task"] and contract == row["protocol_sha256"]
            assert row["seed"] not in seen and row["seed"] >= 400000
            seen.add(row["seed"])
            if row["success"]:
                good.append((path.parent, row))
        if len(good) < 2:
            raise RuntimeError(f"{task}: need more successful expert demonstrations")
        nval = max(1, round(0.1 * len(good)))
        valid = set(rng.choice(len(good), nval, replace=False))
        print(task, len(good) - nval, "train", nval, "validation", flush=True)
        for i, (folder, row) in enumerate(good):
            video, sig = folder / "rgb.bin", folder / "signals.npz"
            assert digest(sig) == row["signals_sha256"] and digest(video) == row["rgb_sha256"]
            with np.load(sig) as arrays:
                x, y, pos = arrays["state"], arrays["action"], arrays["offsets"]
            n = len(x)
            ep = row["episode"]
            assert ep["success"] and ep["steps"] == row["frames"] == n
            assert ep["seed"] == row["seed"] and not (task, row["seed"]) in PLAN
            assert x.shape == y.shape == (n, 16) and np.max(np.ptp(y[:, 8:], axis=0)) < 1e-4
            assert np.isfinite(x).all() and np.isfinite(y).all() and n > EXEC
            assert pos[0] == 0 and len(pos) == n + 1 and np.all(np.diff(pos) > 1000)
            assert pos[-1] == video.stat().st_size
            stream = np.memmap(video, mode="r", dtype=np.uint8)
            for j in [0, n // 2, n - 1]:
                frame = decode(stream[pos[j] : pos[j + 1]])
                assert all(v.std() > 1 for v in frame)
            episodes.append(
                dict(
                    task=task,
                    task_id=t,
                    seed=row["seed"],
                    frames=n,
                    start=start,
                    end=start + n,
                    valid=i in valid,
                    folder=str(folder),
                    rgb_sha256=row["rgb_sha256"],
                    signals_sha256=row["signals_sha256"],
                )
            )
            signals.append(np.stack((x[:, :8], y[:, :8]), axis=1))
            offsets.append(np.stack((pos[:-1], pos[1:]), axis=1))
            start += n

    idx = np.repeat(np.arange(len(episodes)), [e["frames"] for e in episodes])
    tables = {
        k: np.array([e[k] for e in episodes])[idx] for k in ("valid", "task_id", "start", "end")
    }
    state, action = np.concatenate(signals).transpose(1, 0, 2)
    np.savez(
        DATA / "frames.npz",
        episode=idx,
        state=state,
        action=action,
        offsets=np.concatenate(offsets),
        **tables,
    )
    train = ~tables["valid"]
    state_stats = stats(state[train])
    for name, horizon in HORIZON.items():
        # Targets are joint displacement from the last observed pose, plus absolute
        # gripper opening. Sample offsets only within the same training episode.
        ids = np.flatnonzero(train)
        sub = rng.choice(ids, size=min(len(ids), 60000), replace=False)
        samples = []
        for step in range(horizon):
            target = np.clip(
                sub + step - int(name == "dp"), tables["start"][sub], tables["end"][sub] - 1
            )
            a = action[target].copy()
            a[:, :7] -= state[sub, :7]
            samples.append(a)
        write(
            DATA / name / "stats.json",
            {"state": state_stats, "action": stats(np.concatenate(samples))},
        )
    manifest = dict(
        protocol_sha256=contract,
        split_seed=SEED,
        episodes=episodes,
        frames=start,
        train_frames=int(train.sum()),
        valid_frames=int((~train).sum()),
        frames_sha256=digest(DATA / "frames.npz"),
        stats_sha256={m: digest(DATA / m / "stats.json") for m in HORIZON},
    )
    write(DATA / "manifest.json", manifest)
    print("MERGED", len(episodes), start, int(train.sum()), digest(DATA / "manifest.json"))


@lru_cache(maxsize=48)
def open_rgb(path):
    return np.memmap(path, dtype=np.uint8, mode="r")


class Mix14:
    def __init__(self, name):
        self.name = name
        self.manifest = json.loads((DATA / "manifest.json").read_text())
        assert self.manifest["protocol_sha256"] == verify()
        assert digest(DATA / "frames.npz") == self.manifest["frames_sha256"]
        assert digest(DATA / name / "stats.json") == self.manifest["stats_sha256"][name]
        with np.load(DATA / "frames.npz") as f:
            self.data = dict(f)
        self.paths = [Path(row["folder"]) / "rgb.bin" for row in self.manifest["episodes"]]
        self.history = np.arange(1 - HISTORY[name], 1)
        self.future = np.arange(HORIZON[name]) - int(name == "dp")

    def targeted_pool(self, pool, task):
        d = self.data
        if ACT_SAMPLING in ("early160", "early160_2x5"):
            return pool[pool - d["start"][pool] < 160]
        windows = []
        for lo in np.unique(d["start"][pool]):
            hi = d["end"][lo]
            grip = d["action"][lo:hi, 7]
            centers = closure_frames(grip, GRASP_THRESHOLDS[task])
            if not len(centers):
                raise ValueError(f"{task} episode at frame {lo} has no closure")
            for center in centers:
                windows.append(np.arange(max(lo, lo + center - 40), min(hi, lo + center + 41)))
        return np.unique(np.concatenate(windows))

    def sample(self, n, valid=False):
        # Interleave 2 standard scenes twice and the other 12 once. An episode's
        # duration cannot increase the total probability allocated to its task.
        cycle = list(range(14)) if valid else [*range(14), 0, 1]
        tiles = (n + len(cycle) - 1) // len(cycle)
        gen = np.random.default_rng(SEED + int(valid))
        tasks = gen.permuted(np.tile(cycle, (tiles, 1)), axis=1).reshape(-1)[:n]
        out = np.empty(n, np.int64)
        for t in range(len(TASKS)):
            pool = np.flatnonzero((self.data["task_id"] == t) & (self.data["valid"] == valid))
            choice = np.random.default_rng(SEED + 1000 * int(valid) + t + 100)
            out[tasks == t] = choice.choice(pool, size=(tasks == t).sum())
            task = TASKS[t]
            if not valid and self.name == "act" and ACT_SAMPLING != "uniform" and task in GRASP_THRESHOLDS and (ACT_SAMPLING != "early160_2x5" or not task.startswith("2x10")):
                positions = np.flatnonzero(tasks == t)
                quota = len(positions) // 4
                if quota:
                    targeted = self.targeted_pool(pool, task)
                    rng = np.random.default_rng(SEED + 2000 + t)
                    slots = rng.choice(positions, size=quota, replace=False)
                    out[slots] = rng.choice(targeted, size=quota)
        return out

    def __getitem__(self, i):
        d = self.data
        lo, hi = d["start"][i], d["end"][i]
        obs = np.maximum(i + self.history, lo)
        ids = i + self.future
        video = open_rgb(self.paths[d["episode"][i]])
        frames = np.stack([decode(video[a:b]) for a, b in d["offsets"][obs]])
        return frames, d["state"][obs], d["action"][ids.clip(lo, hi - 1)], (ids < lo) | (ids >= hi)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    prepare()
