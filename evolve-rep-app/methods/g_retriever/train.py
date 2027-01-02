"""Train G-Retriever on the retrieved one-hop GTSQA subgraphs.

Writes CHECKPOINTS/<run>: best.pt (lowest validation loss), last.pt (with optimizer, for resuming),
log.jsonl and summary.json, and pushes them to R2 after every epoch. Rerun the same command to resume.

Run with: .venv/bin/python evolve-rep-app/methods/g_retriever/train.py [--lora] [--llm qwen3-4b]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from dataclasses import asdict

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CHECKPOINTS, LLMS, Config
from data import SubgraphDataset, collate
from model import GRetriever
from run_config import current_command, record, session


def learning_rate(epoch: float, c: Config) -> float:
    """Linear warm-up, then half-cycle cosine decay. `epoch` is fractional."""
    if epoch < c.warmup_epochs:
        return c.lr * epoch / c.warmup_epochs
    progress = (epoch - c.warmup_epochs) / (c.epochs - c.warmup_epochs)
    return c.min_lr + (c.lr - c.min_lr) * 0.5 * (1 + math.cos(math.pi * progress))


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate(model, loader) -> float:
    model.eval()
    with torch.no_grad():
        return sum(model(batch).item() for batch in loader) / len(loader)


def train(model: GRetriever, train_set, val_set, folder, push: bool = False, max_steps: int | None = None,
          stop_after: int | None = None) -> dict:
    """`max_steps` cuts every epoch short, for timing; `stop_after` ends after that many epochs, for testing resume."""
    c = model.config
    folder.mkdir(parents=True, exist_ok=True)
    params = list(model.trainable().values())
    optimizer = torch.optim.AdamW(params, lr=c.lr, weight_decay=c.weight_decay, betas=c.betas)
    first, best, best_epoch, seconds = 0, float("inf"), -1, 0.0
    if (folder / "last.pt").exists():
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        if last["config"] != json.loads(json.dumps(asdict(c))) and last["config"] != asdict(c):
            raise ValueError(f"{folder} holds a run with other settings")
        model.load_trained_state(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        first, best, best_epoch, seconds = (last[k] for k in ("epoch", "best", "best_epoch", "seconds"))
        first += 1
        print(f"resuming at epoch {first}", flush=True)

    def log(**entry):
        print(json.dumps(entry), flush=True)
        with open(folder / "log.jsonl", "a") as handle:
            handle.write(json.dumps(entry) + "\n")

    val_loader = DataLoader(val_set, c.batch_size, collate_fn=collate, num_workers=2, pin_memory=True)
    began = time.time() - seconds
    for epoch in range(first, c.epochs):
        if epoch - best_epoch > c.patience and best_epoch >= 0:
            break
        seed_everything(c.seed * 1000 + epoch)  # the same order and dropout, whether resumed or not
        loader = DataLoader(train_set, c.batch_size, shuffle=True, drop_last=True, collate_fn=collate, num_workers=4,
                            pin_memory=True, generator=torch.Generator().manual_seed(c.seed * 1000 + epoch))
        model.train()
        total, recent, steps = 0.0, [], min(len(loader), max_steps or len(loader))
        for step, batch in enumerate(loader):
            if step == steps:
                break
            optimizer.zero_grad()
            loss = model.backward(batch)
            norm = torch.nn.utils.clip_grad_norm_(params, c.grad_clip)
            if (step + 1) % c.lr_every == 0:
                optimizer.param_groups[0]["lr"] = learning_rate(epoch + step / len(loader), c)
            optimizer.step()
            recent.append(loss.item())
            if not math.isfinite(recent[-1]):
                raise FloatingPointError(f"loss is {recent[-1]} at epoch {epoch}, step {step}")
            total += recent[-1]
            if (step + 1) % 50 == 0 or step + 1 == steps:
                log(epoch=epoch, step=step + 1, of=steps, loss=round(float(np.mean(recent)), 4), grad_norm=round(norm.item(), 3),
                    lr=optimizer.param_groups[0]["lr"], seconds=round(time.time() - began),
                    gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
                recent = []
        val_loss = validate(model, val_loader)
        if val_loss < best:
            best, best_epoch = val_loss, epoch
            model.save(folder / "best.pt", epoch=epoch, val_loss=val_loss)
        seconds = time.time() - began
        model.save(folder / "last.pt", optimizer=optimizer.state_dict(), epoch=epoch, best=best, best_epoch=best_epoch,
                   seconds=seconds)
        log(epoch=epoch, train_loss=total / steps, val_loss=val_loss, best_epoch=best_epoch, seconds=round(seconds))
        finished = epoch - best_epoch >= c.patience or epoch + 1 == c.epochs
        summary = {"run": folder.name, "finished": finished, "epochs_run": epoch + 1, "best_epoch": best_epoch,
                   "best_val_loss": best, "train_seconds": round(seconds), "config": asdict(c)}
        (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        if push and subprocess.run(["push", f"checkpoints/{folder.name}"], stdout=subprocess.DEVNULL).returncode:
            log(epoch=epoch, warning="push to R2 failed")
        if finished or (stop_after and epoch + 1 - first >= stop_after):
            break
    return json.loads((folder / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--llm", choices=LLMS, default="qwen3-4b")
    parser.add_argument("--lora", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    config = Config(llm=args.llm, lora=args.lora, seed=args.seed)
    seed_everything(config.seed)
    model = GRetriever(config)
    count = lambda name: sum(p.numel() for key, p in model.trainable().items() if key.startswith(name))
    trainable = {"gnn": count("gnn"), "projector": count("projector"), "lora": count("llm")}
    print("trainable:", trainable, flush=True)
    record(config, trainable, session(current_command()))
    sets = [SubgraphDataset(split, model.prompt) for split in ("train", "val")]
    print(json.dumps(train(model, *sets, CHECKPOINTS / config.run_name, push=True), indent=2))


if __name__ == "__main__":
    main()
