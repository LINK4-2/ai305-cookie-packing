"""Fresh, single-device training with a fixed wall-clock budget per policy."""

import argparse
import copy
import fcntl
import json
import math
import os
import random
import time

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import REV
from data14 import EXEC, HISTORY, HORIZON, SEED, Mix14
from nets14 import Policy14
from protocol14 import DATA, ROOT, digest, verify, write

# Updates, per-device microbatch, accumulation, LR, checkpoint interval, seconds.
# The four caps together reserve less than five hours of single-GPU training.
RUNS = {
    "act": (22000, 32, 1, 5e-5, 2000, 1950),
    "dp": (22000, 32, 1, 1e-4, 2000, 2550),
    "rdt": (6500, 2, 4, 3e-5, 500, 5200),
    "pi05": (6500, 4, 2, 2.5e-5, 500, 7100),
}
assert sum(spec[-1] for spec in RUNS.values()) < 5 * 3600


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def gpu(batch):
    return [x.cuda(non_blocking=True) for x in batch]


@torch.inference_mode()
def validate(policy, loader):
    policy.model.net.eval()
    errors, counts = [], []
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(SEED + 17)
        for batch in loader:
            rgb, state, action, pad = gpu(batch)
            start = int(policy.name == "dp")
            span = slice(start, start + EXEC)
            with torch.autocast("cuda", torch.bfloat16):
                pred = policy.predict(rgb, state)
            assert pred.shape == action[:, span].shape
            valid = (~pad[:, span]).unsqueeze(-1)
            errors.append(((pred - action[:, span]).abs() * valid).sum((0, 1)))
            counts.append(valid.sum())
    mae = torch.stack(errors).sum(0) / sum(counts)
    if not torch.isfinite(mae).all():
        raise FloatingPointError("Non-finite validation prediction")
    return {"mae": mae.mean().item(), "joints": mae[:7].mean().item(), "grip": mae[7].item()}


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=RUNS)
    parser.add_argument("--microbatch", type=int)
    args = parser.parse_args()
    name = args.model
    steps, batch, accum, lr, interval, budget = RUNS[name]
    if args.microbatch:
        assert batch % args.microbatch == 0
        accum *= batch // args.microbatch
        batch = args.microbatch
    root = ROOT / name
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".train.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert torch.cuda.device_count() == 1, "Expose one CUDA device with base14/env.sh"
    cfg = dict(
        model=name,
        seed=SEED,
        planned_steps=steps,
        microbatch=batch,
        accum=accum,
        lr=lr,
        horizon=HORIZON[name],
        history=HISTORY[name],
        exec_steps=EXEC,
        target="relative_joint_7_absolute_grip",
        checkpoint_interval=interval,
        max_seconds=budget,
        protocol=verify(),
        manifest=digest(DATA / "manifest.json"),
        versions={k: v for k, v in REV.items() if k != "data"},
        gpu=os.environ["CUDA_VISIBLE_DEVICES"],
        gpu_name=torch.cuda.get_device_name(),
    )
    if (root / "done.json").exists():
        done = json.loads((root / "done.json").read_text())
        assert done["config"] == cfg and digest(root / "best.pt") == done["checkpoint"]
        print("ALREADY_TRAINED", name)
        return
    write(root / "config.json", cfg)
    print("FRESH_BASE_OR_RECOVERY", name, cfg, flush=True)
    random.seed(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32 = True
    demo = Mix14(name)
    policy = Policy14(name)
    m = policy.model
    net = m.net
    ema = copy.deepcopy(net).eval().requires_grad_(False) if name == "dp" else None
    params = net.get_optim_params() if name == "act" else list(m.params.values())
    opt = torch.optim.AdamW(
        params,
        lr=lr,
        weight_decay=1e-6 if name == "dp" else 1e-4,
        betas=(0.9, 0.95 if name == "pi05" else 0.999),
        fused=True,
    )
    warmup = 500 if name in ("act", "dp") else 300

    def factor(s):
        t = max(0, (s - warmup) / (steps - warmup))
        return min(1.0, (s + 1) / warmup) * (0.55 + 0.45 * math.cos(math.pi * t))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, factor)
    last, best, elapsed = 0, float("inf"), 0
    resume = root / "resume.pt"
    if resume.exists():
        c = torch.load(resume, map_location="cpu", weights_only=True, mmap=True)
        assert c["config"] == cfg
        m.load(c["weights"])
        if ema is not None:
            ema.load_state_dict(c["ema"])
        opt.load_state_dict(c["opt"])
        scheduler.load_state_dict(c["scheduler"])
        torch.set_rng_state(c["rng"])
        torch.cuda.set_rng_state(c["cuda"])
        last, best, elapsed = c["step"], c["best"], c["elapsed"]
        del c
    ids = demo.sample(steps * batch * accum)
    train = iter(
        DataLoader(
            demo,
            batch_size=batch,
            sampler=ids[last * batch * accum :],
            num_workers=8 if batch >= 16 else 4,
            prefetch_factor=2,
            pin_memory=True,
            generator=torch.Generator().manual_seed(SEED),
        )
    )
    val = DataLoader(
        demo,
        batch_size=min(16, batch),
        sampler=demo.sample(224, valid=True),
        num_workers=2,
        pin_memory=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    losses = []
    step = last
    while step < steps:
        step += 1
        net.train()
        opt.zero_grad(set_to_none=True)
        for _ in range(accum):
            with torch.autocast("cuda", torch.bfloat16):
                loss = policy.loss(*gpu(next(train)))
            (loss / accum).backward()
            losses.append(loss.detach().float())
        grad = torch.nn.utils.clip_grad_norm_(list(m.params.values()), 1.0, error_if_nonfinite=True)
        if step == last + 1 and not grad.item() > 0:
            raise RuntimeError("Empty gradients")
        opt.step()
        scheduler.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(ema.parameters()), list(net.parameters()), max(1e-4, (1 + step) ** -0.75)
                )
        seconds = elapsed + time.monotonic() - start
        stop = seconds >= budget - (165 if name in ("rdt", "pi05") else 65) or step == steps
        check = stop or step % interval == 0
        if check or step in (last + 1, last + 10) or step % 100 == 0:
            record = dict(
                step=step,
                sec=round(seconds, 2),
                grad=grad.item(),
                loss=torch.stack(losses).mean().item(),
                lr=opt.param_groups[0]["lr"],
                peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
            )
            losses.clear()
            if check:
                m.net = ema if ema is not None else net
                record["validation"] = stats = validate(policy, val)
                if stats["mae"] < best:
                    best = stats["mae"]
                    save(
                        root / "best.pt",
                        dict(config=cfg, step=step, metrics=stats, weights=m.weights()),
                    )
                m.net = net
                if not stop:
                    save(
                        resume,
                        dict(
                            config=cfg,
                            step=step,
                            best=best,
                            weights=m.weights(),
                            ema=ema.state_dict() if ema is not None else None,
                            opt=opt.state_dict(),
                            scheduler=scheduler.state_dict(),
                            rng=torch.get_rng_state(),
                            cuda=torch.cuda.get_rng_state(),
                            elapsed=elapsed + time.monotonic() - start,
                        ),
                    )
            print(json.dumps(record), flush=True)
            with (root / "metrics.jsonl").open("a") as f:
                print(json.dumps(record), file=f)
        if stop:
            break
    torch.cuda.synchronize()
    duration = elapsed + time.monotonic() - start
    selected = torch.load(root / "best.pt", map_location="cpu", mmap=True, weights_only=True)
    counts = np.bincount(demo.data["task_id"][ids[: step * batch * accum]], minlength=14)
    assert (counts > 0).all() and selected["config"] == cfg
    assert selected["metrics"]["mae"] == best
    done = dict(
        config=cfg,
        steps=step,
        train_seconds=round(duration, 2),
        best_step=selected["step"],
        validation=selected["metrics"],
        checkpoint=digest(root / "best.pt"),
        training_samples_by_task=counts.tolist(),
        peak_gib=record["peak_gib"],
    )
    write(root / "done.json", done)
    print("TRAIN_COMPLETE", name, step, duration, best, flush=True)


if __name__ == "__main__":
    main()
