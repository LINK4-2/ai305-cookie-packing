"""Train the same four policy families from their original initializations."""

import torch

from common import CAMS, Learner
from data14 import EXEC
from large import RDT, Pi05
from protocol14 import DATA


def local_actions(state, target):
    out = target.clone()
    out[..., :7] -= state[:, -1:, :7]
    return out


def absolute_actions(state, target):
    out = target.float().clone()
    out[..., :7] += state[:, -1:, :7]
    return out


class RDT14(RDT):
    def build(self):
        super().build()
        for m in (self.net.img_adaptor, *self.net.model.blocks[-4:]):
            m.float().requires_grad_(True)
        s = self.stats["action"]
        lo, hi = [torch.tensor(s[k], device="cuda") for k in ("q01", "q99")]
        self.affine["action"] = (hi + lo) / 2, (hi - lo).clamp_min(1e-5) / 2

    def sample(self, inputs, noise):
        # Same DPM-Solver recurrence as RDTRunner. Supply per-episode noise so
        # parallel simulations do not share a random stream.
        net = self.net
        mask = inputs["action_mask"]
        lang, img, state = net.adapt_conditions(
            inputs["lang_tokens"],
            inputs["img_tokens"],
            torch.cat((inputs["state_tokens"], mask), dim=-1),
        )
        x = noise.to(dtype=state.dtype)
        scheduler = net.noise_scheduler_sample
        scheduler.set_timesteps(net.num_inference_timesteps)
        mask = mask.expand(-1, net.pred_horizon, -1)
        for timestep in scheduler.timesteps:
            traj = net.state_adaptor(torch.cat((x, mask), dim=-1))
            output = net.model(
                torch.cat((state, traj), dim=1),
                inputs["ctrl_freqs"],
                timestep[None].to(x.device),
                lang,
                img,
                lang_mask=inputs["lang_attn_mask"],
            )
            x = scheduler.step(output, timestep, x).prev_sample.to(dtype=state.dtype)
        return x[:, :EXEC, self.slots].float()


class Policy14:
    def __init__(self, name):
        cls = {"rdt": RDT14, "pi05": Pi05, "act": Learner, "dp": Learner}[name]
        self.model = cls(name, stats_dir=DATA / name)
        self.name = name
        if name == "dp":
            self.model.net.diffusion.num_inference_steps = 10

    def loss(self, rgb, state, action, pad):
        target = local_actions(state, action)
        if self.name == "rdt":
            target = self.model.normalize(target, "action")
        return self.model.loss(rgb, state, target, pad)

    def noise(self, seeds, size, dtype=torch.float32):
        if seeds is None:
            return None
        tensors = []
        for seed in seeds:
            gen = torch.Generator(device="cuda").manual_seed(seed)
            tensors.append(torch.randn(size, dtype=dtype, device="cuda", generator=gen))
        return torch.stack(tensors)

    def predict(self, rgb, state, seeds=None):
        m = self.model
        batch = m.inputs(rgb, state)
        if self.name == "rdt":
            noise = self.noise(seeds, (64, 128), torch.bfloat16)
            if noise is None:
                pred = m.net.predict_action(**batch)[:, :EXEC, m.slots]
            else:
                pred = m.sample(batch, noise)
        elif self.name == "dp":
            batch["observation.images"] = torch.stack([batch[k] for k in CAMS], dim=2)
            pred = m.net.diffusion.generate_actions(batch, noise=self.noise(seeds, (16, 8)))
        elif self.name == "pi05":
            pred = m.net.predict_action_chunk(batch, noise=self.noise(seeds, (50, 32)))
        else:
            pred = m.net.predict_action_chunk(batch)
        center, scale = m.affine["action"]
        return absolute_actions(state, pred[:, :EXEC, :8].float() * scale + center)
