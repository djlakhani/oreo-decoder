"""Settings of G-Retriever (arXiv 2402.07630). Values follow the paper, and the official code where it is silent."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

WORKSPACE = Path(os.environ.get("WORKSPACE", "/workspace"))
ONEHOP_DIR = WORKSPACE / "processed" / "v1" / "gtsqa-1hop"
GRAPH_DIR = WORKSPACE / "processed" / "v1" / "gtsqa-1hop-gretriever"
PCST_DIR = WORKSPACE / "processed" / "v2" / "gtsqa-1hop-gretriever-pcst"
CHECKPOINTS = WORKSPACE / "checkpoints"
SPLITS = ("train", "val", "test")

ENCODER = "sentence-transformers/all-roberta-large-v1"
ENCODER_REVISION = "cf74d8acd4f198de950bf004b262e6accfed5d2c"


@dataclass(frozen=True)
class LLM:
    repo: str
    revision: str
    template_args: dict = field(default_factory=dict)  # extra arguments of the chat template


LLMS = {
    "qwen3-4b": LLM("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c", {"enable_thinking": False}),
    "llama3.2-3b": LLM("meta-llama/Llama-3.2-3B-Instruct", "0cb88a4f764b7a12671c53f0838cd831a0843b95",
                       {"date_string": "26 Jul 2024"}),  # fixed, or the prompt would change daily
}


@dataclass
class Config:
    llm: str = "qwen3-4b"
    lora: bool = False
    seed: int = 0
    # retrieval (the paper's WebQSP setting)
    topk_nodes: int = 3
    topk_edges: int = 5
    edge_cost: float = 0.5
    # graph encoder and projector
    gnn_in: int = 1024
    gnn_hidden: int = 1024
    gnn_layers: int = 4
    gnn_heads: int = 4
    gnn_dropout: float = 0.0
    projector_hidden: int = 2048
    # LoRA
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_targets: tuple = ("q_proj", "v_proj")
    # text limits, in tokens
    max_txt_len: int = 512
    max_new_tokens: int = 32
    # optimization
    batch_size: int = 8
    lr: float = 1e-5
    min_lr: float = 5e-6
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 0.1
    lr_every: int = 2  # the official `grad_steps`: the learning rate changes every 2 steps, nothing is accumulated
    epochs: int = 10
    warmup_epochs: float = 1.0
    patience: int = 2

    @property
    def run_name(self) -> str:
        return f"gretriever-{self.llm}-{'lora' if self.lora else 'frozen'}-s{self.seed}"
