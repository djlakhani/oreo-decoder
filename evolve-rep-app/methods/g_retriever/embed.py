"""Embed every distinct entity label, relation label and question once with G-Retriever's text encoder.

Writes to PCST_DIR/embeddings: entities.npy, relations.npy, questions.npy (fp16, normalized),
entity_text.npy (entity code -> row of entities.npy) and question_ids.npy (row -> question id).

Run with: .venv/bin/python evolve-rep-app/methods/g_retriever/embed.py
"""
from __future__ import annotations

import time

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config import ENCODER, ENCODER_REVISION, GRAPH_DIR, ONEHOP_DIR, PCST_DIR

TOKENS_PER_BATCH = 65536


class Encoder:
    """all-roberta-large-v1: mean pooling over tokens, then L2 normalization, as in the official code."""

    def __init__(self, device="cuda"):
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER, revision=ENCODER_REVISION)
        self.model = AutoModel.from_pretrained(ENCODER, revision=ENCODER_REVISION, dtype=torch.float16).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, texts: list[str], log_every: int = 200) -> np.ndarray:
        ids = []
        for start in range(0, len(texts), 50000):
            ids += self.tokenizer(texts[start:start + 50000], truncation=True, max_length=512)["input_ids"]
        lengths = np.array([len(i) for i in ids])
        order = np.argsort(-lengths, kind="stable")
        out = np.empty((len(texts), self.model.config.hidden_size), np.float16)
        start, batches, began = 0, 0, time.time()
        while start < len(order):
            width = int(lengths[order[start]])
            rows = order[start:start + min(TOKENS_PER_BATCH // width, 4096)]
            tokens = torch.full((len(rows), width), self.tokenizer.pad_token_id)
            mask = torch.zeros((len(rows), width), dtype=torch.long)
            for i, row in enumerate(rows):
                tokens[i, :lengths[row]] = torch.tensor(ids[row])
                mask[i, :lengths[row]] = 1
            tokens, mask = tokens.to(self.device), mask.to(self.device)
            hidden = self.model(input_ids=tokens, attention_mask=mask)[0].float()
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            out[rows] = F.normalize(pooled, dim=1).half().cpu().numpy()
            start += len(rows)
            batches += 1
            if batches % log_every == 0:
                print(f"{start}/{len(order)} texts, {start / (time.time() - began):.0f}/s", flush=True)
        return out


def main():
    out = PCST_DIR / "embeddings"
    out.mkdir(parents=True, exist_ok=True)
    labels = pq.read_table(ONEHOP_DIR / "entities.parquet")["label"].combine_chunks()
    row_of: dict[str, int] = {}
    entity_text = np.array([row_of.setdefault(label.lower(), len(row_of)) for label in labels.to_pylist()], np.int32)
    questions = pq.read_table(GRAPH_DIR / "questions.parquet")
    print(f"{len(entity_text)} entities, {len(row_of)} distinct labels", flush=True)

    encoder = Encoder()
    np.save(out / "relations.npy", encoder(pq.read_table(ONEHOP_DIR / "relations.parquet")["label"].to_pylist()))
    np.save(out / "questions.npy", encoder(questions["question"].to_pylist()))
    np.save(out / "question_ids.npy", questions["id"].to_numpy())
    np.save(out / "entity_text.npy", entity_text)
    np.save(out / "entities.npy", encoder(list(row_of)))
    print("done", flush=True)


if __name__ == "__main__":
    main()
