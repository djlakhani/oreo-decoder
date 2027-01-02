"""Checks with the real LLM before a long run.

  smoke.py time [--lora]     seconds per training step and GPU memory, and an estimate for the full run
  smoke.py overfit [--lora]  learn 32 questions by heart, then generate their answers
"""
import argparse
import time

import torch
from torch.utils.data import DataLoader

from config import Config
from data import SubgraphDataset, collate
from model import GRetriever
from train import seed_everything

parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=["time", "overfit"])
parser.add_argument("--lora", action="store_true")
parser.add_argument("--llm", default="qwen3-4b")
args = parser.parse_args()

config = Config(llm=args.llm, lora=args.lora)
seed_everything(0)
model = GRetriever(config)
timing = args.mode == "time"
data = SubgraphDataset("train", model.prompt, None if timing else 32)
optimizer = torch.optim.AdamW(model.trainable().values(), lr=config.lr if timing else 3e-4,
                              weight_decay=config.weight_decay, betas=config.betas)
loader = DataLoader(data, 8, shuffle=True, drop_last=True, collate_fn=collate, num_workers=4)


def step(batch) -> float:
    optimizer.zero_grad()
    loss = model(batch)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.trainable().values(), config.grad_clip)
    optimizer.step()
    return loss.item()


if timing:
    for i, batch in enumerate(loader):
        if i == 10:
            began = time.time()
        if i == 90:
            break
        step(batch)
    per_step = (time.time() - began) / 80
    for size in ("context", "nodes"):  # the worst cases for memory: longest texts, then largest graphs
        largest = sorted(range(len(data)), key=lambda i: -len(data.rows[i][size]))[:8]
        step(collate([data[i] for i in largest]))
    print(f"{per_step:.3f} s/step, {per_step * len(loader) / 60:.1f} min/epoch without validation, "
          f"{per_step * len(loader) * 10 / 3600:.1f} h for 10 epochs, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
else:
    for epoch in range(40):
        losses = [step(batch) for batch in loader]
        if epoch % 5 == 0 or epoch == 39:
            print(epoch, round(sum(losses) / len(losses), 4), flush=True)
    model.eval()
    items = [data[i] for i in range(32)]
    answers = [a for i in range(0, 32, 8) for a in model.generate(collate(items[i:i + 8]))]
    for item, answer in list(zip(items, answers))[:6]:
        print(repr(item["question"]), "|", repr(item["label"]), "|", repr(answer))
    print("exact:", sum(a.strip() == i["label"] for i, a in zip(items, answers)), "of 32")
