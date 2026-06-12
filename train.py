import torch

from dataset import *
from model import TinyGPT

torch.set_num_threads(4)

model = TinyGPT(vocab_size)

params = sum(
    p.numel()
    for p in model.parameters()
)

print(f"Parameters: {params:,}")

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-3
)

steps = 3000

for step in range(steps):

    xb, yb = get_batch("train")

    _, loss = model(xb, yb)

    optimizer.zero_grad()

    loss.backward()

    optimizer.step()

    if step % 100 == 0:
        print(
            f"step {step} "
            f"loss {loss.item():.4f}"
        )

torch.save(
    model.state_dict(),
    "checkpoints/model.pt"
)
