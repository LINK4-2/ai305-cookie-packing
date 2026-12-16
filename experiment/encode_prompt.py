"""Cache the fixed course prompt once on CPU using the RDT language encoder."""

from pathlib import Path

import sentencepiece
import torch
from common import PROMPT
from transformers import T5Config, T5EncoderModel

torch.set_num_threads(16)
path = Path("models/t5")
tok = sentencepiece.SentencePieceProcessor(model_file=str(path / "spiece.model"))
ids = torch.tensor([tok.encode(PROMPT, add_eos=True)])
assert ids.tolist() == [[12607, 8, 2387, 1367, 5, 1]]
mask = torch.ones_like(ids)
state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True)
with torch.device("meta"):
    model = T5EncoderModel(T5Config.from_pretrained(path))
state = {k: v for k, v in state.items() if k.startswith("encoder.") or k == "shared.weight"}
state.setdefault("encoder.embed_tokens.weight", state["shared.weight"])
model.load_state_dict(state, strict=True, assign=True)
model.eval()
with torch.inference_mode():
    encoded = model(input_ids=ids, attention_mask=mask).last_hidden_state
assert encoded.shape[-1] == 4096 and torch.isfinite(encoded).all()
print("T5", ids, encoded.shape, encoded.std().item(), flush=True)
torch.save({"prompt": PROMPT, "lang": encoded.bfloat16(), "mask": mask.bool()}, "cache/prompt.tmp")
Path("cache/prompt.tmp").replace("cache/prompt.pt")
