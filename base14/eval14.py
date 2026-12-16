"""Evaluate complete course episodes with independent simulators and shared GPU inference."""

import argparse
import fcntl
import json
import multiprocessing as mp
import time
from collections import deque
from multiprocessing.connection import wait

import numpy as np

from data14 import EXEC, HISTORY, SEED
from evaluate import Policy
from protocol14 import (
    COURSE_PROMPT,
    DATA,
    PLAN,
    ROOT,
    TASKS,
    course_max_steps,
    digest,
    evaluate_one,
    verify,
    write,
)

BATCH = dict(act=24, dp=16, rdt=6, pi05=8)


class RecordedPolicy(Policy):
    """Log only observable position, gripper and issued actions for post-run analysis."""

    def reset(self, context):
        super().reset(context)
        self.trace = []

    def act(self, observation, task):
        action = super().act(observation, task)
        if (self.step - 1) % EXEC == 0:
            self.trace.append(
                np.concatenate(
                    (
                        observation["observation.state"][:8],
                        np.ravel(observation["observation.eef_pose"])[:3],
                        action[:8],
                    )
                )
            )
        return action


def simulate(pipe, queue, name, cameras, contract, ck):
    while True:
        item = queue.get()
        if item is None:
            pipe.send(None)
            return
        task, seed = item
        print("BEGIN", name, task, seed, flush=True)
        policy = RecordedPolicy(pipe, name + "/" + task, HISTORY[name], cameras, COURSE_PROMPT)
        ep = evaluate_one(policy, name, task, seed, contract, ck)
        assert ep["steps"] == policy.step
        np.savez_compressed(
            ROOT / name / "traces" / f"{task}-{seed}.npz", trace=np.array(policy.trace, np.float32)
        )


def batches(active, limit):
    # Round-robin order ensures a busy worker cannot starve a slower one.
    order = deque(active)
    while order:
        ready = set(wait(order))
        if len(ready) < min(limit, len(order)):
            time.sleep(0.004)
            ready.update(wait(order, timeout=0))
        rows = []
        for _ in range(len(order)):
            pipe = order.popleft()
            if pipe in ready:
                item = pipe.recv()
                if item is None:
                    continue
                rows.append((pipe, item))
            order.append(pipe)
            if len(rows) == limit:
                break
        if rows:
            yield rows


def serve(policy, requests):
    import torch

    seeds, steps, frames, states = zip(*(item for pipe, item in requests))
    noise = [SEED + seed * 100003 + step for seed, step in zip(seeds, steps)]
    pred = (
        policy.predict(
            torch.from_numpy(np.stack(frames)).cuda(),
            torch.from_numpy(np.stack(states)).cuda(),
            noise,
        )
        .cpu()
        .numpy()
    )
    if pred.shape != (len(requests), EXEC, 8) or not np.isfinite(pred).all():
        raise ValueError("Invalid command sequence")
    for (pipe, _), result in zip(requests, pred):
        pipe.send(result)


def run(name, contract, ck, jobs, workers, limit):
    import torch
    from common import CAMS, PROMPT
    from nets14 import Policy14

    assert torch.cuda.device_count() == 1 and PROMPT == COURSE_PROMPT
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    policy = Policy14(name)
    policy.model.load(ck["weights"])
    policy.model.net.eval()
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    n = min(workers, len(jobs))
    for job in jobs + [None] * n:
        queue.put(job)
    children = {}
    count = 0
    start = time.monotonic()
    try:
        for _ in range(n):
            parent, child = ctx.Pipe()
            proc = ctx.Process(
                target=simulate, args=(child, queue, name, CAMS, contract, ck["sha"])
            )
            proc.start()
            child.close()
            children[parent] = proc
        with torch.inference_mode(), torch.autocast("cuda", torch.bfloat16):
            for requests in batches(children, limit):
                while requests:
                    chunk = requests[:limit]
                    try:
                        serve(policy, chunk)
                    except torch.cuda.OutOfMemoryError:
                        if len(chunk) == 1:
                            raise
                        limit = max(1, len(chunk) // 2)
                        print("REDUCING_BATCH", limit, flush=True)
                        torch.cuda.empty_cache()
                        continue
                    count += len(chunk)
                    if count == len(chunk) or count // 2000 > (count - len(chunk)) // 2000:
                        print(
                            "INFERENCE",
                            name,
                            count,
                            "chunks",
                            len(chunk),
                            "batch",
                            round(time.monotonic() - start, 2),
                            "s",
                            round(torch.cuda.max_memory_allocated() / 2**30, 2),
                            "GiB",
                            flush=True,
                        )
                    requests = requests[limit:]
        for proc in children.values():
            proc.join()
            assert proc.exitcode == 0
    finally:
        for pipe, proc in children.items():
            pipe.close()
            if proc.is_alive():
                proc.terminate()
                proc.join()


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=BATCH)
    parser.add_argument("--workers", default=32, type=int)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    assert args.workers > 0 and (args.batch or 1) > 0
    name = args.model
    root = ROOT / name
    lock = (root / ".eval.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    contract = verify()
    done = json.loads((root / "done.json").read_text())
    cfg = done["config"]
    assert cfg["model"] == name and cfg["protocol"] == contract
    assert digest(DATA / "manifest.json") == cfg["manifest"]
    manifest = json.loads((DATA / "manifest.json").read_text())
    assert digest(DATA / name / "stats.json") == manifest["stats_sha256"][name]
    sha = digest(root / "best.pt")
    assert done["checkpoint"] == sha and min(done["training_samples_by_task"]) > 0
    ck = torch.load(root / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    assert ck["config"] == cfg and ck["step"] == done["best_step"]
    ck["sha"] = sha
    (root / "traces").mkdir(exist_ok=True)
    jobs = []
    for task, seed in PLAN:
        if (root / "episodes" / f"{task}-{seed}.json").is_file():
            evaluate_one(None, name, task, seed, contract, sha)
        else:
            jobs.append((task, seed))
    jobs.sort(key=lambda pair: -course_max_steps(pair[0]))
    limit = args.batch or BATCH[name]
    print(
        "PENDING",
        name,
        len(jobs),
        "of",
        len(PLAN),
        sha,
        "workers",
        args.workers,
        "batch",
        limit,
        flush=True,
    )
    if jobs:
        run(name, contract, ck, jobs, args.workers, limit)
    assert verify() == contract
    counts = {}
    for task in TASKS:
        eps = [evaluate_one(None, name, t, seed, contract, sha) for t, seed in PLAN if t == task]
        counts[task] = dict(
            n=len(eps), success=sum(e["success"] for e in eps), score=sum(e["score"] for e in eps)
        )
    write(root / "summary.json", counts)
    print("EVAL_COMPLETE", name, len(PLAN), sum(c["success"] for c in counts.values()), flush=True)


if __name__ == "__main__":
    main()
