"""The basic-profile subset of the pinned course-v1 benchmark."""

import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
from a3_dual_arm_sim.workflows.course_benchmark_cli import _source_hashes, build_course_schedule
from a3_dual_arm_sim.workflows.course_protocol import (
    COURSE_BASE_TASKS,
    COURSE_PROMPT,
    COURSE_PROTOCOL,
    course_max_steps,
)

RUN = os.getenv("BASE14_RUN", "base14")
if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", RUN):
    raise ValueError("Use a simple run name for BASE14_RUN")
ROOT = Path("runs") / RUN
DATA = Path("data/base14")
SIM = "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"
CASES = [c for c in build_course_schedule(standard_profile="basic")[0] if c["group"] != "bonus"]
TASKS = tuple(c["task"] for c in CASES)
PLAN = [(c["task"], i) for c in CASES for i in range(c["episodes"])]
assert TASKS == COURSE_BASE_TASKS and len(PLAN) == 80
assert COURSE_PROTOCOL == "course-v1" and COURSE_PROMPT == "Fill the target box."
assert all(c["profile"] == "basic" for c in CASES)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(path)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    assert (
        subprocess.check_output(["git", "-C", "code/a3", "rev-parse", "HEAD"], text=True).strip()
        == SIM
    )
    subprocess.run(["git", "-C", "code/a3", "diff", "--exit-code", "HEAD"], check=True)
    protocol = dict(
        commit=SIM,
        protocol=COURSE_PROTOCOL,
        profile="basic",
        prompt=COURSE_PROMPT,
        cases=CASES,
        max_steps={t: course_max_steps(t) for t in TASKS},
        source_hashes=_source_hashes(),
        seed_start=0,
        total=len(PLAN),
    )
    path = ROOT / "protocol.json"
    if path.exists():
        assert json.loads(path.read_text()) == protocol
    else:
        write(path, protocol)
    return digest(path)


def benchmark(task):
    assert task in TASKS
    return make_cookie_benchmark(
        task, protocol=COURSE_PROTOCOL, profile="basic", max_steps=course_max_steps(task)
    )


def evaluate_one(policy, name, task, seed, fingerprint, checkpoint=None):
    path = ROOT / name / "episodes" / f"{task}-{seed}.json"
    assert (task, seed) in PLAN
    if path.exists():
        old = json.loads(path.read_text())
        assert old["protocol_sha256"] == fingerprint and old["checkpoint"] == checkpoint
        return old["episode"]
    data = (
        benchmark(task)
        .evaluate(policy, num_episodes=1, seed_start=seed, workers=1, verbose=False)
        .to_dict()
    )
    (ep,) = data["episodes"]
    assert ep["seed"] == seed and ep["randomization"]["task_instruction"] == COURSE_PROMPT
    assert ep["randomization"]["profile"] == "basic" and ep["steps"] <= course_max_steps(task)
    write(
        path,
        dict(
            model=name,
            task=task,
            seed=seed,
            protocol_sha256=fingerprint,
            checkpoint=checkpoint,
            episode=ep,
        ),
    )
    print(
        name, task, seed, ep["success"], ep["score"], ep["steps"], ep["failure_reason"], flush=True
    )
    return ep
