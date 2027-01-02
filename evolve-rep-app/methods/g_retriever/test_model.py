"""Prompt, sizes, gradients, schedule and resume, on tiny random LLMs on the CPU. Needs the Qwen3 tokenizer.

Run with: .venv/bin/python -m pytest evolve-rep-app/methods/g_retriever/test_model.py
"""
import math
from types import SimpleNamespace

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from torch_geometric.data import Data
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

import train as training
from config import LLMS, PCST_DIR, Config
from data import collate
from model import GraphTransformer, GRetriever, group_by_length

SPEC = LLMS["qwen3-4b"]
TOKENIZER = AutoTokenizer.from_pretrained(SPEC.repo, revision=SPEC.revision)
SMALL = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
             vocab_size=len(TOKENIZER) + 300)


def tiny(kind="qwen", **settings):
    torch.manual_seed(0)
    llm = Qwen3ForCausalLM(Qwen3Config(**SMALL, head_dim=8)) if kind == "qwen" else LlamaForCausalLM(LlamaConfig(**SMALL))
    return GRetriever(Config(**{"gnn_in": 16, "gnn_hidden": 16, "projector_hidden": 24, **settings}), llm.float(), TOKENIZER)


def examples(model, n):
    rng = np.random.default_rng(0)
    for i in range(n):
        nodes, edges = int(rng.integers(2, 7)), int(rng.integers(1, 9))
        graph = Data(x=torch.randn(nodes, 16), edge_attr=torch.randn(edges, 16), edge_index=torch.randint(0, nodes, (2, edges)))
        label = "paris|rome" if i % 2 else "a fairly long answer"
        yield {"id": i, "question": "Where?", "label": label, "graph": graph, "answer": model.prompt.answer(label),
               "context": model.prompt.context("node_id,node_attr\n" * (i + 1), "Where?")}


@pytest.mark.parametrize("kind", ["qwen", "llama"])
@pytest.mark.parametrize("lora", [False, True])
def test_only_the_intended_weights_learn(kind, lora):
    model = tiny(kind, lora=lora)
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    batch = collate(list(examples(model, 4)))
    optimizer = torch.optim.AdamW(model.trainable().values(), lr=1e-2)
    for _ in range(2):  # LoRA's A gets a gradient only once B is no longer zero
        optimizer.zero_grad()
        model.train()(batch).backward()
        optimizer.step()
    changed = {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    assert changed == set(model.trainable())
    assert all(name.startswith(("gnn.", "projector.")) or "lora_" in name for name in changed)
    assert any("lora_" in name for name in changed) == lora
    assert len(model.eval().generate(batch)) == 4


def test_loss_matches_unpadded_full_logits():
    model = tiny().eval()
    items = list(examples(model, 3))
    total = count = 0
    for item in items:  # one at a time there is no padding
        embeds, mask = model.inputs(model.graph_tokens(collate([item])["graph"]), [item["context"] + item["answer"]])
        logits = model.llm(inputs_embeds=embeds, attention_mask=mask).logits[0]
        n = len(item["answer"])
        total += torch.nn.functional.cross_entropy(logits[-n - 1:-1], torch.tensor(item["answer"]), reduction="sum")
        count += n
    assert torch.allclose(model(collate(items)), total / count, atol=1e-4)


@pytest.mark.parametrize("lora", [False, True])
def test_grouping_keeps_loss_and_gradients(lora):
    model = tiny(lora=lora, lora_dropout=0.0).train()
    if lora:  # B starts at zero, which would hide A's gradient
        for name, p in model.trainable().items():
            if "lora_B" in name:
                torch.nn.init.normal_(p, std=0.1)
    batch, results = collate(list(examples(model, 8))), []
    for groups in ([list(range(8))], None, [[5, 0], [1, 7, 2], [3], [6, 4]]):
        model.zero_grad()
        if groups and len(groups) == 1:
            loss = model(batch, groups)  # the plain padded batch
            loss.backward()
        else:
            loss = model.backward(batch, groups)
        results.append((loss.item(), {name: p.grad.clone() for name, p in model.trainable().items()}))
    for loss, grads in results[1:]:
        assert loss == pytest.approx(results[0][0], rel=1e-5)
        for name, grad in grads.items():
            assert torch.allclose(grad, results[0][1][name], rtol=1e-3, atol=1e-6), name


def test_groups():
    assert group_by_length([150] * 8) == [list(range(8))]
    groups = group_by_length([600, 100, 110, 120, 620, 90, 100, 100])
    assert sorted(sum(groups, [])) == list(range(8)) and sorted(map(len, groups)) == [2, 6]


def test_prompt_text():
    prompt = tiny().prompt
    text = TOKENIZER.decode(prompt.before) + "<graph>" + TOKENIZER.decode(prompt.context("DESC\n", "Who?") + prompt.answer("x|y"))
    assert text == ("<|im_start|>user\n<graph>DESC\nQuestion: Who?\nAnswer: <|im_end|>\n<|im_start|>assistant\n"
                    "<think>\n\n</think>\n\nx|y<|im_end|>")
    assert len(prompt.context("word " * 2000, "Who?")) == 512 + len(prompt.context("", "Who?"))
    assert len(prompt.answer("word " * 200)) == 33


@pytest.mark.skipif(not (PCST_DIR / "val.parquet").exists(), reason="run retrieve.py first")
def test_partial_tokenization_is_exact():
    prompt = tiny().prompt
    texts = [t for t in pq.read_table(PCST_DIR / "val.parquet")["desc"].to_pylist() if 20480 < len(t) < 300000]
    assert len(texts) > 50
    for text in texts:
        assert prompt.start(text, 512) == prompt.encode(text)[:512]


@pytest.mark.parametrize("hidden,expected", [(2560, 28_338_688), (3072, 29_387_776)])
def test_sizes(hidden, expected):
    with torch.device("meta"):
        projector = torch.nn.Sequential(torch.nn.Linear(1024, 2048), torch.nn.Linear(2048, hidden))
        gnn = GraphTransformer(Config())
    assert sum(p.numel() for m in (gnn, projector) for p in m.parameters()) == expected


def test_schedule_matches_official():
    def official(LR, epoch, args):  # src/utils/lr_schedule.py
        min_lr = 5e-6
        if epoch < args.warmup_epochs:
            return LR * epoch / args.warmup_epochs
        return min_lr + (LR - min_lr) * 0.5 * (1.0 + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.num_epochs - args.warmup_epochs)))
    for epoch in np.linspace(0, 10, 101):
        assert training.learning_rate(epoch, Config()) == pytest.approx(official(1e-5, epoch, SimpleNamespace(warmup_epochs=1, num_epochs=10)))


def test_resume_equals_uninterrupted(tmp_path):
    def run(folder, **kw):
        model = tiny(lora=True, epochs=4, batch_size=4, lr=1e-3)
        items = list(examples(model, 12))
        return training.train(model, items, items[:6], tmp_path / folder, **kw), model
    straight, a = run("a")
    run("b", stop_after=2)
    resumed, b = run("b")
    assert resumed["best_val_loss"] == straight["best_val_loss"] and resumed["epochs_run"] == straight["epochs_run"]
    for name, tensor in a.trained_state().items():
        assert torch.equal(tensor, b.trained_state()[name]), name
