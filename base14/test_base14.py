"""Verify the official run inventory, batching, action conversion and pooled data."""

import json
import multiprocessing as mp
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from common import CAMS, STATE
from data14 import EXEC, HISTORY, HORIZON, Mix14
from eval14 import RecordedPolicy, batches
from nets14 import absolute_actions, local_actions
from protocol14 import (
    CASES,
    COURSE_PROMPT,
    DATA,
    PLAN,
    ROOT,
    TASKS,
    course_max_steps,
    verify,
)
from train14 import RUNS


def test_benchmark():
    assert verify()
    assert len(set(PLAN)) == len(PLAN) == 80
    assert len(TASKS) == len(CASES) == 14
    assert sum(x[-1] for x in RUNS.values()) < 5 * 3600
    for t in TASKS:
        assert [s for task, s in PLAN if t == task] == list(range(10 if t in TASKS[:2] else 5))
        assert course_max_steps(t) == (12000 if t.startswith("2x10") else 6000)


def test_expert():
    if not (ROOT / "expert/summary.json").exists():
        pytest.skip("Run the optional expert benchmark before checking its raw episodes")
    counts = json.loads((ROOT / "expert/summary.json").read_text())
    contract = verify()
    for t in TASKS:
        es = []
        for task, seed in PLAN:
            if t != task:
                continue
            r = json.loads((ROOT / "expert/episodes" / f"{t}-{seed}.json").read_text())
            assert r["protocol_sha256"] == contract and r["model"] == "expert"
            assert r["task"] == t and r["seed"] == seed and r["checkpoint"] is None
            ep = r["episode"]
            assert ep["seed"] == seed and ep["score"] == ep["cookies_in_target"]
            assert ep["randomization"]["task_instruction"] == COURSE_PROMPT
            assert ep["randomization"]["profile"] == "basic"
            es.append(ep)
        assert counts[t] == dict(
            n=len(es), success=sum(e["success"] for e in es), score=sum(e["score"] for e in es)
        )


def test_action_conversion():
    state, target = torch.randn(4, 2, 8), torch.randn(4, 50, 8)
    delta = local_actions(state, target)
    assert torch.equal(delta[..., 7], target[..., 7])
    torch.testing.assert_close(absolute_actions(state, delta), target)


def test_request_drain():
    pipes = [mp.Pipe() for _ in range(7)]
    for i, (_, child) in enumerate(pipes):
        child.send(i)
        child.send(None)
    chunks = list(batches([p for p, _ in pipes], 3))
    assert [len(chunk) for chunk in chunks] == [3, 3, 1]
    assert sorted(i for chunk in chunks for _, i in chunk) == list(range(7))
    for parent, child in pipes:
        parent.close()
        child.close()


def test_step_history():
    records = []
    pipe = SimpleNamespace(send=records.append, recv=lambda: np.zeros((EXEC, 8)))
    policy = RecordedPolicy(pipe, "test", 2, CAMS, COURSE_PROMPT)
    for seed in (0, 1):
        policy.reset(SimpleNamespace(seed=seed))
        for step in range(EXEC + 1):
            obs = {k: np.full((4, 4, 3), step, dtype="uint8") for k in CAMS}
            obs[STATE] = np.full(16, step + seed, dtype=float)
            obs["observation.eef_pose"] = np.zeros(14)
            command = policy.act(obs, COURSE_PROMPT)
            assert command.shape == (16,) and np.all(command[8:] == seed)
        assert np.shape(policy.trace) == (2, 19)
        assert records[-2][1] == 0 and np.all(records[-2][2] == 0)
        assert np.array_equal(records[-1][2][:, 0, 0, 0, 0], [EXEC - 1, EXEC])


@pytest.mark.parametrize("name", HORIZON)
def test_pool(name):
    data = Mix14(name)
    train, val = data.sample(1600), data.sample(224, valid=True)
    d = data.data
    assert not d["valid"][train].any() and d["valid"][val].all()
    assert set(d["episode"][train]).isdisjoint(d["episode"][val])
    assert np.array_equal(np.bincount(d["task_id"][train]), [200, 200] + [100] * 12)
    assert np.array_equal(np.bincount(d["task_id"][val]), [16] * 14)
    episodes = data.manifest["episodes"]
    assert set(Counter(ep["task"] for ep in episodes)) == set(TASKS)
    assert len(set(ep["seed"] for ep in episodes)) == len(episodes)
    assert all(ep["seed"] >= 400000 for ep in episodes)
    assert data.manifest["frames"] == len(d["state"])
    assert (DATA / name / "stats.json").is_file()
    for i in [episodes[1]["start"], episodes[-1]["start"]]:
        rgb, state, action, pad = data[i]
        assert rgb.shape == (HISTORY[name], 3, 256, 256, 3)
        assert np.array_equal(state[0], state[-1])
        assert np.array_equal(action[int(name == "dp")], d["action"][i])
        assert pad[0] == (name == "dp")
        _, _, end_actions, end_pad = data[i - 1]
        assert np.array_equal(end_actions[-1], d["action"][i - 1])
        assert end_pad.sum() == HORIZON[name] - 1 - int(name == "dp")
