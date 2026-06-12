import torch

from dataset import *
from model import TinyGPT

model = TinyGPT(vocab_size)

model.load_state_dict(
    torch.load(
        "checkpoints/model.pt",
        map_location="cpu"
    )
)

model.eval()

context = torch.zeros(
    (1, 1),
    dtype=torch.long
)

tokens = model.generate(
    context,
    max_new_tokens=500
)[0].tolist()

print(decode(tokens))
