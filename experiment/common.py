"""Shared batch, normalization and inference contract for the four A3 policies."""

import json
from pathlib import Path

import torch
from torch.nn import functional as F

DATA = Path("data/base14")
CAMS = [f"observation.images.{v}" for v in ("front", "left_wrist", "right_wrist")]
PROMPT = "Fill the target box."
STATE = "observation.state"
HORIZON = {"act": 50, "dp": 16, "rdt": 64, "pi05": 50}
HISTORY = {"act": 1, "dp": 2, "rdt": 2, "pi05": 1}
EXEC = 8
SIM = "2c36be484fe4f3eb5abc1c73c03597a887ef68fd"
REV = {
    "sim": SIM,
    "rdt_code": "cd79363a1387e8f81c7724d070ef7e45fd23150f",
    "rdt": "robotics-diffusion-transformer/rdt-1b@eb09036cc64ca4945051acbd1bd581d30a1d7711",
    "pi05": "lerobot/pi05_base@22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0",
    "lerobot": "0.5.1",
}


def features(name):
    from lerobot.configs.types import FeatureType, PolicyFeature

    ins = {k: PolicyFeature(FeatureType.VISUAL, (3, 224, 224)) for k in CAMS}
    ins[STATE] = PolicyFeature(FeatureType.STATE, (8,))
    return {
        "input_features": ins,
        "output_features": {"action": PolicyFeature(FeatureType.ACTION, (8,))},
        "n_action_steps": EXEC,
        "device": "cpu" if name == "pi05" else "cuda",
        "push_to_hub": False,
    }


class Learner:
    def __init__(self, name, stats_dir=None):
        stats_dir = stats_dir or DATA / name
        self.name = name
        self.stats = json.loads((stats_dir / "stats.json").read_text())
        self.affine = {}
        for key, stat in self.stats.items():
            s = {k: torch.tensor(v, device="cuda") for k, v in stat.items()}
            if name == "act":
                self.affine[key] = s["mean"], s["std"]
            elif name == "rdt":
                self.affine[key] = 0, 1
            else:
                lo, hi = (s["min"], s["max"]) if name == "dp" else (s["q01"], s["q99"])
                self.affine[key] = (lo + hi) * 0.5, (hi - lo).clamp_min(1e-6) * 0.5
        self.mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
        self.build()
        self.net.cuda()
        self.params = {k: p for k, p in self.net.named_parameters() if p.requires_grad}
        assert self.params
        print(
            "Trainable",
            sum(p.numel() for p in self.params.values()),
            "of",
            sum(p.numel() for p in self.net.parameters()),
            flush=True,
        )

    def build(self):
        if self.name == "act":
            from lerobot.policies.act.configuration_act import ACTConfig
            from lerobot.policies.act.modeling_act import ACTPolicy

            cfg = ACTConfig(**features("act"), chunk_size=50)
            self.net = ACTPolicy(cfg)
        elif self.name == "dp":
            from lerobot.policies.diffusion.configuration_diffusion import (
                DiffusionConfig,
            )
            from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

            cfg = DiffusionConfig(
                **features("dp"),
                n_obs_steps=2,
                horizon=16,
                noise_scheduler_type="DDIM",
                num_inference_steps=16,
                do_mask_loss_for_padding=True,
                down_dims=(256, 512, 1024),
            )
            self.net = DiffusionPolicy(cfg)
        else:
            raise ValueError(self.name)

    def normalize(self, x, key):
        center, scale = self.affine[key]
        return (x - center) / scale

    def images(self, rgb, side=224):
        b, h, n = rgb.shape[:3]
        x = rgb.flatten(0, 2).permute(0, 3, 1, 2).float().div_(255)
        x = F.interpolate(x, (side, side), mode="bilinear", align_corners=False)
        if self.name in ("act", "dp"):
            x = (x - self.mean) / self.std
        return x.reshape(b, h, n, 3, side, side)

    def inputs(self, rgb, state):
        x = self.images(rgb)
        if self.name != "dp":
            x, state = x[:, -1], state[:, -1]
        return {STATE: self.normalize(state, "state"), **dict(zip(CAMS, x.unbind(-4)))}

    def loss(self, rgb, state, action, pad):
        batch = self.inputs(rgb, state)
        batch.update(action=self.normalize(action, "action"), action_is_pad=pad)
        return self.net(batch)[0]

    def predict(self, rgb, state):
        batch = self.inputs(rgb, state)
        if self.name == "dp":
            batch["observation.images"] = torch.stack([batch[k] for k in CAMS], dim=2)
            pred = self.net.diffusion.generate_actions(batch)
        else:
            pred = self.net.predict_action_chunk(batch)
        center, scale = self.affine["action"]
        return pred[:, :EXEC, :8].float() * scale + center

    def weights(self):
        if self.name in ("dp", "act"):
            return self.net.state_dict()
        return {k: v.detach() for k, v in self.params.items()}

    def load(self, weights):
        if self.name in ("dp", "act"):
            self.net.load_state_dict(weights, strict=True)
            return
        if weights.keys() != self.params.keys():
            raise ValueError("Incompatible fine-tuned layers")
        with torch.no_grad():
            for k, v in weights.items():
                self.params[k].copy_(v)
