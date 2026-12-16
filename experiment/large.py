"""Use local, hash-checked pretrained weights. Fail closed on key mismatches."""

import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from common import EXEC, PROMPT, REV, STATE, Learner, features
from safetensors import safe_open
from safetensors.torch import load_file


class Pi05(Learner):
    def build(self):
        from lerobot.policies.pi05.configuration_pi05 import PI05Config
        from lerobot.policies.pi05.modeling_pi05 import PI05Policy
        from transformers import AutoTokenizer

        cfg = PI05Config(
            **features("pi05"),
            dtype="bfloat16",
            chunk_size=50,
            num_inference_steps=10,
            freeze_vision_encoder=True,
            train_expert_only=True,
            gradient_checkpointing=True,
        )
        self.net = PI05Policy(cfg)
        raw = load_file("models/pi05_base/model.safetensors")
        fixed = self.net._fix_pytorch_state_dict_keys(raw, cfg)
        remapped = {(k if k.startswith("model.") else "model." + k): v for k, v in fixed.items()}
        self.net.load_state_dict(remapped, strict=True)
        print("PI05 pretrained tensors loaded", len(remapped), flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained("models/tokenizer", local_files_only=True)
        # The flow expert never uses its vocabulary head. Keep trainable weights
        # in FP32 for AdamW, use BF16 autocast for matrix multiplication.
        expert = self.net.model.paligemma_with_expert.gemma_expert
        expert.lm_head.requires_grad_(False)
        for p in self.net.parameters():
            if p.requires_grad:
                p.data = p.data.float()

    def inputs(self, rgb, state):
        from lerobot.utils.constants import (
            OBS_LANGUAGE_ATTENTION_MASK,
            OBS_LANGUAGE_TOKENS,
        )

        batch = super().inputs(rgb, state)
        bins = np.linspace(-1, 1, 257)[:-1]
        discrete = np.digitize(batch[STATE].cpu().numpy(), bins) - 1
        text = [f"Task: {PROMPT}, State: {' '.join(map(str, row))};\nAction: " for row in discrete]
        ids = self.tokenizer(
            text, padding="max_length", truncation=True, max_length=200, return_tensors="pt"
        )
        batch[OBS_LANGUAGE_TOKENS] = ids.input_ids.cuda()
        batch[OBS_LANGUAGE_ATTENTION_MASK] = ids.attention_mask.bool().cuda()
        return batch


class RDT(Learner):
    slots = (50, 51, 52, 53, 54, 55, 56, 60)

    def build(self):
        from models.rdt_runner import RDTRunner
        from transformers import SiglipVisionConfig, SiglipVisionModel

        assert (
            subprocess.check_output(
                ["git", "-C", "code/rdt", "rev-parse", "HEAD"], text=True
            ).strip()
            == REV["rdt_code"]
        )
        cfg = json.loads(Path("models/rdt-1b/config.json").read_text())
        fields = (
            "action_dim",
            "pred_horizon",
            "lang_token_dim",
            "img_token_dim",
            "state_token_dim",
            "max_lang_cond_len",
            "img_cond_len",
            "lang_pos_embed_config",
            "img_pos_embed_config",
        )
        self.net = RDTRunner(config=cfg, **{k: cfg[k] for k in fields})
        state = torch.load(
            "models/rdt-1b/pytorch_model.bin", weights_only=True, map_location="cpu", mmap=True
        )
        self.net.load_state_dict(state, strict=True)
        print("RDT pretrained tensors loaded", len(state), flush=True)
        del state
        self.net.requires_grad_(False)
        for module in (
            self.net.state_adaptor,
            *self.net.model.blocks[-2:],
            self.net.model.final_layer,
        ):
            module.float().requires_grad_(True)
        self.vision = SiglipVisionModel(SiglipVisionConfig.from_pretrained("models/siglip"))
        with safe_open("models/siglip/model.safetensors", framework="pt", device="cpu") as f:
            keys = f.keys()
            vision = {k: f.get_tensor(k) for k in keys if k.startswith("vision_model.")}
            self.vision.load_state_dict(vision, strict=True)
        self.vision.eval().requires_grad_(False).bfloat16().cuda()
        embedding = torch.load("cache/prompt.pt", weights_only=True, map_location="cpu")
        assert embedding["prompt"] == PROMPT
        self.lang, self.mask = embedding["lang"].cuda(), embedding["mask"].cuda()

    def sparse(self, x):
        y = torch.zeros(*x.shape[:-1], 128, device=x.device)
        y[..., self.slots] = x
        return y

    @torch.no_grad()
    def inputs(self, rgb, state):
        b = len(rgb)
        pixels = self.images(rgb, side=384).flatten(0, 2) * 2 - 1
        images = self.vision(pixel_values=pixels.bfloat16()).last_hidden_state
        return {
            "lang_tokens": self.lang.expand(b, -1, -1),
            "lang_attn_mask": self.mask.expand(b, -1),
            "img_tokens": images.reshape(b, 4374, 1152),
            "state_tokens": self.sparse(state[:, -1:]),
            "action_mask": self.sparse(torch.ones_like(state[:, -1:])),
            "ctrl_freqs": torch.full((b,), 20, device=state.device),
        }

    def loss(self, rgb, state, action, pad):
        # RDT's native trajectory objective repeats the terminal action at the end.
        return self.net.compute_loss(**self.inputs(rgb, state), action_gt=self.sparse(action))

    def predict(self, rgb, state):
        traj = self.net.predict_action(**self.inputs(rgb, state))
        return traj[:, :EXEC, self.slots].float()
