"""Prompts and batches for G-Retriever, from the retrieved subgraphs."""
from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
import torch
from torch_geometric.data import Batch, Data

from config import GRAPH_DIR, PCST_DIR, Config

MARK = "<<CONTENT>>"


class Prompt:
    """Token ids in the official order, inside the model's own chat template:
    [turn start] <graph token> [graph text] [question] [turn end, assistant start] [answer] [end of turn]"""

    def __init__(self, tokenizer, config: Config, template_args: dict):
        self.tokenizer, self.config = tokenizer, config
        text = tokenizer.apply_chat_template([{"role": "user", "content": MARK}], tokenize=False,
                                             add_generation_prompt=True, **template_args)
        before, after = text.split(MARK)
        self.before, self.after = self.encode(before), self.encode(after)
        self.pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def encode(self, text: str) -> list[int]:
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def start(self, text: str, n: int) -> list[int]:
        """The first n tokens. Only the beginning of a long text is tokenized, with a wide margin after token n."""
        head = text[:40 * n]
        ids = self.encode(head)
        if len(head) < len(text) and len(ids) < 2 * n:
            ids = self.encode(text)
        return ids[:n]

    def context(self, desc: str, question: str) -> list[int]:
        """Everything after the graph token, up to the answer."""
        return self.start(desc, self.config.max_txt_len) + self.encode(f"Question: {question}\nAnswer: ") + self.after

    def answer(self, label: str) -> list[int]:
        return self.encode(label)[:self.config.max_new_tokens] + [self.tokenizer.eos_token_id]


class SubgraphDataset(torch.utils.data.Dataset):
    def __init__(self, split: str, prompt: Prompt, limit: int | None = None):
        load = lambda name, **kw: np.load(PCST_DIR / "embeddings" / f"{name}.npy", **kw)
        self.entities, self.entity_text = load("entities", mmap_mode="r"), load("entity_text", mmap_mode="r")
        self.relations = load("relations")
        text = {q["id"]: q for q in pq.read_table(GRAPH_DIR / "questions.parquet").to_pylist()}
        self.rows = []
        for row in pq.read_table(PCST_DIR / f"{split}.parquet").slice(0, limit).to_pylist():
            q = text[row["id"]]
            self.rows.append({
                "id": row["id"], "question": q["question"], "label": q["label"],
                "context": prompt.context(row["desc"], q["question"]), "answer": prompt.answer(q["label"]),
                "nodes": np.array(row["node_entity"]), "relations": np.array(row["edge_relation"], dtype=np.int64),
                "edge_index": torch.tensor([row["src"], row["dst"]], dtype=torch.long),
            })

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        row = self.rows[i]
        graph = Data(x=torch.from_numpy(self.entities[self.entity_text[row["nodes"]]]).float(),
                     edge_index=row["edge_index"], edge_attr=torch.from_numpy(self.relations[row["relations"]]).float())
        return {**{k: row[k] for k in ("id", "question", "label", "context", "answer")}, "graph": graph}


def collate(items: list[dict]) -> dict:
    batch = {key: [item[key] for item in items] for key in items[0]}
    batch["graph"] = Batch.from_data_list(batch["graph"])
    return batch
