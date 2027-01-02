"""G-Retriever: a graph transformer and a projector give the LLM one soft token describing the subgraph."""
from __future__ import annotations

from dataclasses import asdict

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import TransformerConv, global_mean_pool
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import LLMS, Config
from data import Prompt


class GraphTransformer(nn.Module):
    """As in the official src/model/gnn.py."""

    def __init__(self, c: Config):
        super().__init__()
        sizes = [c.gnn_in] + [c.gnn_hidden] * (c.gnn_layers - 1)
        self.convs = nn.ModuleList(TransformerConv(size, c.gnn_hidden // c.gnn_heads, heads=c.gnn_heads,
                                                   edge_dim=c.gnn_in, dropout=c.gnn_dropout) for size in sizes)
        self.norms = nn.ModuleList(nn.BatchNorm1d(c.gnn_hidden) for _ in sizes[1:])
        self.dropout = c.gnn_dropout

    def forward(self, x, edge_index, edge_attr):
        for conv, norm in zip(self.convs, self.norms):
            x = F.dropout(F.relu(norm(conv(x, edge_index, edge_attr))), self.dropout, self.training)
        return self.convs[-1](x, edge_index, edge_attr)


def load_llm(config: Config, device="cuda"):
    spec = LLMS[config.llm]
    tokenizer = AutoTokenizer.from_pretrained(spec.repo, revision=spec.revision)
    llm = AutoModelForCausalLM.from_pretrained(spec.repo, revision=spec.revision, dtype=torch.bfloat16, device_map=device)
    return llm, tokenizer


def group_by_length(lengths: list[int], overhead: int = 256) -> list[list[int]]:
    """Split a batch where that saves the most padding; a further LLM call costs about `overhead` tokens."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    best = [(0, [])]  # cheapest grouping of the first n questions in order of length
    for end in range(1, len(order) + 1):
        best.append(min((best[start][0] + (end - start) * lengths[order[end - 1]] + overhead,
                         best[start][1] + [order[start:end]]) for start in range(end)))
    return best[-1][1]


class GRetriever(nn.Module):
    def __init__(self, config: Config, llm=None, tokenizer=None):
        super().__init__()
        self.config = config
        if llm is None:
            llm, tokenizer = load_llm(config)
        device = llm.device
        llm.requires_grad_(False)
        if config.lora:
            from peft import LoraConfig, get_peft_model
            llm = get_peft_model(llm, LoraConfig(
                r=config.lora_r, lora_alpha=config.lora_alpha, lora_dropout=config.lora_dropout,
                target_modules=list(config.lora_targets), bias="none", task_type="CAUSAL_LM"))
        self.llm = llm
        self.prompt = Prompt(tokenizer, config, LLMS[config.llm].template_args)
        self.gnn = GraphTransformer(config).to(device)
        self.projector = nn.Sequential(nn.Linear(config.gnn_hidden, config.projector_hidden), nn.Sigmoid(),
                                       nn.Linear(config.projector_hidden, llm.config.hidden_size)).to(device)

    @property
    def device(self):
        return self.projector[0].weight.device

    def graph_tokens(self, graph) -> torch.Tensor:
        graph = graph.to(self.device, non_blocking=True)
        nodes = self.gnn(graph.x, graph.edge_index, graph.edge_attr)
        return self.projector(global_mean_pool(nodes, graph.batch, graph.num_graphs))

    def inputs(self, graph_tokens: torch.Tensor, token_ids: list[list[int]]):
        """Left-padded embeddings [turn start] <graph token> [token_ids] and their mask."""
        before = self.prompt.before
        width = max(map(len, token_ids)) + len(before) + 1
        ids = torch.full((len(token_ids), width), self.prompt.pad)
        mask, slot = torch.zeros_like(ids), []
        for i, tokens in enumerate(token_ids):
            start = width - len(tokens) - len(before) - 1
            ids[i, start:] = torch.tensor(before + [self.prompt.pad] + tokens)
            mask[i, start:] = 1
            slot.append(start + len(before))
        embeds = self.llm.get_input_embeddings()(ids.to(self.device)).detach().clone()
        embeds[torch.arange(len(slot)), torch.tensor(slot)] = graph_tokens.to(embeds.dtype)
        return embeds, mask.to(self.device)

    def group_losses(self, batch: dict, graph_tokens: torch.Tensor, groups: list[list[int]] | None = None):
        """One loss per group of similarly long questions; they add up to the mean over the batch's answer tokens.
        Grouping only avoids computing padding."""
        answers = batch["answer"]
        sequences = [c + a for c, a in zip(batch["context"], answers)]
        count = sum(map(len, answers))
        for group in groups or group_by_length([len(s) for s in sequences]):
            embeds, mask = self.inputs(graph_tokens[group], [sequences[i] for i in group])
            keep = max(len(answers[i]) for i in group)
            target = torch.full((len(group), keep), -100)
            for row, i in enumerate(group):
                target[row, -len(answers[i]):] = torch.tensor(answers[i])
            positions = (mask.cumsum(1) - 1).clamp(min=0)
            # Only the last positions have targets, so only their logits are computed.
            logits = self.llm(inputs_embeds=embeds, attention_mask=mask, position_ids=positions, use_cache=False,
                              logits_to_keep=keep + 1).logits[:, :-1]
            yield F.cross_entropy(logits.float().flatten(0, 1), target.to(self.device).flatten(), ignore_index=-100,
                                  reduction="sum") / count

    def forward(self, batch: dict, groups=None) -> torch.Tensor:
        """Mean cross-entropy over the answer tokens of the batch."""
        return sum(self.group_losses(batch, self.graph_tokens(batch["graph"]), groups))

    def backward(self, batch: dict, groups=None) -> torch.Tensor:
        """The gradients of `forward`, holding only one group's LLM activations at a time. Returns the loss."""
        graph_tokens = self.graph_tokens(batch["graph"])  # the whole batch at once, as BatchNorm requires
        leaf, total = graph_tokens.detach().requires_grad_(), 0.0
        for loss in self.group_losses(batch, leaf, groups):
            loss.backward()
            total = total + loss.detach()
        graph_tokens.backward(leaf.grad)
        return total

    @torch.inference_mode()
    def generate(self, batch: dict) -> list[str]:
        """Greedy answers, at most max_new_tokens long."""
        embeds, mask = self.inputs(self.graph_tokens(batch["graph"]), batch["context"])
        out = self.llm.generate(inputs_embeds=embeds, attention_mask=mask, max_new_tokens=self.config.max_new_tokens,
                                do_sample=False, temperature=None, top_p=None, top_k=None,
                                eos_token_id=self.prompt.tokenizer.eos_token_id, pad_token_id=self.prompt.pad)
        return self.prompt.tokenizer.batch_decode(out, skip_special_tokens=True)

    # ------------------------------------------------ trained part only

    def trainable(self) -> dict[str, nn.Parameter]:
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def trained_state(self) -> dict[str, torch.Tensor]:
        """Trainable weights, plus the running statistics of the GNN's BatchNorm layers."""
        buffers = {f"gnn.{name}": b for name, b in self.gnn.named_buffers()}
        return {name: t.detach().cpu().clone() for name, t in {**self.trainable(), **buffers}.items()}

    def load_trained_state(self, state: dict[str, torch.Tensor]):
        if state.keys() != self.trained_state().keys():
            raise ValueError("The checkpoint does not match this model")
        self.load_state_dict(state, strict=False)

    @classmethod
    def from_checkpoint(cls, path, llm=None, tokenizer=None) -> "GRetriever":
        saved = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(Config(**saved["config"]), llm, tokenizer)
        model.load_trained_state(saved["model"])
        return model.eval()

    def save(self, path, **extra):
        temporary = path.with_suffix(".tmp")
        torch.save({"config": asdict(self.config), "model": self.trained_state(), **extra}, temporary)
        temporary.replace(path)
