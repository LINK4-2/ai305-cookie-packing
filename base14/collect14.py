"""Record course experts with non-evaluation seeds through the upstream Recorder API."""

import argparse
import concurrent.futures as cf
import fcntl
import json
import multiprocessing as mp
import os
import shutil
import traceback

import cv2
import numpy as np

from protocol14 import COURSE_PROMPT, DATA, TASKS, benchmark, digest, verify, write

RAW = DATA / "expert"
CAMS = ("front", "left_wrist", "right_wrist")
QUOTA = {task: 56 if task in ("2x5", "2x10") else 28 for task in TASKS}
SEED0 = 400000
MAX_ROUNDS = 8


def init_worker(devices):
    # Spawned children import MuJoCo before this initializer but create their
    # first EGL display only on the first camera observation.
    card = devices[(mp.current_process()._identity[-1] - 1) % len(devices)]
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(card)
    cv2.setNumThreads(1)


class Recorder:
    def __init__(self, path):
        self.path = path
        self.stream = (path / "rgb.bin").open("wb")
        self.offsets = [0]
        self.frames = []

    def start_episode(self, context, controller_type):
        assert context.task == COURSE_PROMPT
        self.controller = controller_type

    def add_frame(self, observation, action):
        views = np.concatenate([observation[f"observation.images.{c}"] for c in CAMS])
        assert views.shape == (768, 256, 3) and views.dtype == np.uint8
        ok, jpeg = cv2.imencode(
            ".jpg", cv2.cvtColor(views, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 97]
        )
        assert ok and jpeg.size > 1000
        self.stream.write(jpeg)
        self.offsets.append(self.stream.tell())
        row = [
            observation["observation." + k].copy()
            for k in ("state", "eef_pose", "force", "velocity")
        ]
        self.frames.append((*row, np.asarray(action, dtype=np.float32).copy()))

    def finish_episode(self, success):
        assert success
        self.stream.close()
        arrays = {
            key: np.stack(values)
            for key, values in zip(
                ("state", "pose", "force", "velocity", "action"), zip(*self.frames)
            )
        }
        assert all(np.isfinite(v).all() for v in arrays.values())
        assert arrays["state"].shape == arrays["action"].shape == (len(self.frames), 16)
        assert np.ptp(arrays["action"][:, 8:], axis=0).max() < 1e-4
        np.savez(self.path / "signals.npz", offsets=np.array(self.offsets), **arrays)

    def discard_episode(self):
        self.stream.close()


def collect(item):
    task, attempt, contract = item
    seed = SEED0 + TASKS.index(task) * 10000 + attempt
    location = RAW / task / str(seed)
    meta = location / "episode.json"
    if meta.exists():
        rec = json.loads(meta.read_text())
        assert rec["protocol_sha256"] == contract and rec["seed"] == seed
        return task, rec["success"]
    location.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(location).free < 2**30:
        raise OSError("Less than 1 GiB free. Free disk space and rerun the same command.")
    recorder = Recorder(location)
    try:
        bench = benchmark(task)
        assert bench.config.control_hz == 20
        try:
            score = bench.run_episode("expert", seed=seed, recorder=recorder)
        except RuntimeError as exc:
            # Only skip known invalid training layouts rejected before the first action.
            reasons = (
                "settled source columns have insufficient clearance",
                "active source cookies remain inside",
                "cookies did not settle",
                "tilted scenario did not retain both tilted cookies",
            )
            if hasattr(recorder, "controller") or not any(msg in str(exc) for msg in reasons):
                raise
            recorder.discard_episode()
            (location / "rgb.bin").unlink(missing_ok=True)
            write(
                meta,
                dict(
                    task=task,
                    seed=seed,
                    success=False,
                    frames=0,
                    protocol_sha256=contract,
                    reset_error=str(exc),
                ),
            )
            print("REJECTED_LAYOUT", task, seed, str(exc), flush=True)
            return task, False
        ep = score.to_dict()
        assert ep["steps"] == len(recorder.frames)
        record = dict(
            task=task,
            seed=seed,
            success=ep["success"],
            frames=ep["steps"],
            controller=recorder.controller,
            protocol_sha256=contract,
            episode=ep,
        )
        if ep["success"]:
            record["rgb_sha256"] = digest(location / "rgb.bin")
            record["signals_sha256"] = digest(location / "signals.npz")
        else:
            (location / "rgb.bin").unlink(missing_ok=True)
        write(meta, record)
        print(task, seed, ep["success"], ep["score"], ep["steps"], ep["failure_reason"], flush=True)
        return task, ep["success"]
    except Exception:
        print(task, seed, traceback.format_exc(), flush=True)
        raise
    finally:
        recorder.stream.close()


def collect_all(workers, devices, smoke=False):
    contract = verify()
    RAW.mkdir(parents=True, exist_ok=True)
    lock = (DATA / ".collect.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    if smoke:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(devices[0])
        cv2.setNumThreads(1)
        _, ok = collect(("2x5", 0, contract))
        if not ok:
            raise RuntimeError("The first expert demo failed. See episode.json.")
        print("SMOKE_OK", RAW / "2x5" / str(SEED0))
        return
    success, tried = dict.fromkeys(TASKS, 0), dict.fromkeys(TASKS, 0)
    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(
        max_workers=workers, mp_context=ctx, initializer=init_worker, initargs=(devices,)
    ) as pool:
        # Deterministic attempt ranges. Interleave tasks to keep both cards supplied.
        for round_no in range(MAX_ROUNDS):
            jobs = [
                (t, tried[t] + i, contract)
                for i in range(max(QUOTA.values()))
                for t in TASKS
                if i < QUOTA[t] - success[t]
            ]
            if not jobs:
                break
            print("ROUND", round_no, len(jobs), flush=True)
            pending = [pool.submit(collect, job) for job in jobs]
            for future in cf.as_completed(pending):
                t, ok = future.result()
                tried[t] += 1
                success[t] += int(ok)
            write(DATA / "progress.json", dict(tried=tried, success=success, goal=QUOTA))
            print("ROUND_COMPLETE", round_no, success, flush=True)
    assert verify() == contract
    assert success == QUOTA, success
    print("COLLECTION_FINISHED", success, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--devices",
        nargs="+",
        type=int,
        default=[int(os.environ.get("MUJOCO_EGL_DEVICE_ID", "0"))],
        help="Physical EGL device indices for rendering",
    )
    parser.add_argument("--smoke", action="store_true", help="Record or reuse one 2x5 demo")
    options = parser.parse_args()
    if options.workers < 1 or min(options.devices) < 0:
        parser.error("Provide a positive worker count and nonnegative GPU indices")
    collect_all(options.workers, options.devices, options.smoke)
