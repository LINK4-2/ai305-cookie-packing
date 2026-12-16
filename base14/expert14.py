"""Evaluate only the official expert on the base tasks. Preserve every failed trial."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

from protocol14 import PLAN, ROOT, TASKS, evaluate_one, verify, write


def run(item):
    task, seed, contract = item
    return evaluate_one("expert", "expert", task, seed, contract)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    contract = verify()
    jobs = [(t, s, contract) for t, s in PLAN]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        scores = list(pool.map(run, jobs))
    assert verify() == contract
    counts = {}
    for task in TASKS:
        es = [ep for (t, _), ep in zip(PLAN, scores) if t == task]
        counts[task] = {
            "n": len(es),
            "success": sum(ep["success"] for ep in es),
            "score": sum(ep["score"] for ep in es),
        }
    write(ROOT / "expert/summary.json", counts)
    print(json.dumps(counts), flush=True)
    print("EXPERT_COMPLETE", len(scores), sum(ep["success"] for ep in scores), flush=True)
