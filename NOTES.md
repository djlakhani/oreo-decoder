# Handover notes: oreo-decoder

## 1. Goal and current status

Compare methods for answering questions over a knowledge graph on the **one-hop questions of GTSQA**. Current task:
the **G-Retriever** baseline (arXiv 2402.07630) with Qwen3-4B; Llama-3.2-3B-Instruct may follow.

- Part 1, setup and training: retrieval is done and verified. Training status: see section 5.
- Part 2, evaluation: **not planned yet. The user wants to agree on the metrics before any evaluation.**
  Do not run anything on the test split before that.

User's decisions: train the frozen LLM first; train the LoRA version only if the frozen training run takes under
2 hours (wall clock, with validation, without embedding and retrieval); batch size 8; seed 0 only.

## 2. Setup

Pod on 2027-01-02: 1 x A40 (46,068 MiB), 46 GB RAM, 9 vCPUs, 200 GB volume at /workspace.
Python 3.11.13, torch 2.14.0+cu130, transformers 5.17.0, peft 0.22.0, torch-geometric 2.8.1, numpy 2.4.6.

```bash
cd /workspace/oreo-decoder && git switch g-retriever
uv sync --group g-retriever          # builds pcst-fast from source, needs a C++ compiler
cd /workspace && pull processed/v1/gtsqa-1hop && pull processed/v1/gtsqa-1hop-gretriever
pull processed/v2/gtsqa-1hop-gretriever-pcst
pull checkpoints                     # finished runs
```

- **Never use the published pcst-fast binary with NumPy 2.** It returns wrong subgraphs without any error
  (for a 3-node path, vertices `[0 0 0]`). `pyproject.toml` forces a source build; `test_retrieve.py` checks it.
- `HF_TOKEN` and `WANDB_API_KEY` are not set. Qwen needs no token. Llama-3.2-3B-Instruct is gated and does.
- Hugging Face warns that this IP's anonymous downloads may be throttled.

## 3. Files

`evolve-rep-app/data/gtsqa/`: builds and loads the v1 dataset (`onehop.py` is the loader).

`evolve-rep-app/methods/g_retriever/`, each run with `.venv/bin/python <file>` from the repo root:

| File | Purpose |
| --- | --- |
| `export_data.py` | v1 one-hop graphs in G-Retriever's text format |
| `config.py` | all settings, LLM registry with pinned revisions, paths |
| `embed.py` | text embeddings of entities, relations, questions (about 4 min) |
| `retrieve.py` | PCST subgraphs for all splits (about 75 s, 8 processes) |
| `report.py` | answer survival, text lengths, truncation |
| `data.py` | prompt and batches |
| `model.py` | GNN, projector, LLM, optional LoRA, `generate`, `GRetriever.from_checkpoint(path)` |
| `train.py` | `[--lora] [--llm qwen3-4b] [--seed 0]`; rerun the same command to resume |
| `smoke.py` | `time` or `overfit`, with the real LLM |
| `official_retrieval.py` | verbatim official function, used only by the test |
| `test_retrieve.py`, `test_model.py` | pytest, about 1 min each |

## 4. R2 contents

`r2info`, 2027-01-02 01:22 UTC, before any checkpoint:

```
processed/v1/                                  98 files       0.87 GB
processed/v2/                                  11 files       3.76 GB
raw/gtsqa/                                     27 files      14.94 GB
```

- `raw/gtsqa`: original dataset, never change.
- `processed/v1/gtsqa-1hop`, `processed/v1/gtsqa-1hop-gretriever`: complete, built at commit `95a6840`.
- `processed/v2/gtsqa-1hop-gretriever-pcst`: complete. Embeddings and retrieved subgraphs, see its README.
- `checkpoints/<run>`: `best.pt`, `last.pt` (with optimizer), `log.jsonl`, `summary.json`.

## 5. Results

Retrieval (`report-qwen3-4b.json`), share of questions:

| | train | val | test |
| --- | --- | --- | --- |
| at least one answer in the subgraph | 92.0% | 91.3% | 86.9% |
| all gold edges in the subgraph | 62.6% | 58.0% | 48.0% |
| text longer than 512 tokens | 23.3% | 26.6% | 41.3% |
| an answer's label visible in the 512-token text | 78.5% | 76.7% | 59.7% |
| answers longer than 32 tokens | 1.2% | 1.0% | 1.3% |

Smoke tests: 32 questions learned by heart (loss 0.0, 32 of 32 generated exactly); 0.96 s per step on the A40, about
34 min per epoch; peak 41.6 GB on a batch of the 8 largest graphs (allocator OOM warnings there are recovered).

Training:

| Run | Status | Command (repo root) | tmux | Log |
| --- | --- | --- | --- | --- |
| `gretriever-qwen3-4b-frozen-s0` | started 2027-01-02 | `.venv/bin/python evolve-rep-app/methods/g_retriever/train.py` | `train` | `/workspace/logs/train_frozen.log`, `/workspace/checkpoints/<run>/log.jsonl` |

## 6. Decisions and dead ends

Settings follow the paper's WebQSP setup, and the official code where the paper is silent: PCST k=3 nodes, k=5 edges,
edge cost 0.5; Graph Transformer with 4 layers, 4 heads, 1024-d; mean pooling to 1 token; projector 1024-2048-LLM
hidden size with Sigmoid; LoRA r=8, alpha=16, dropout 0.05 on q_proj and v_proj; 512 text and 32 answer tokens; AdamW,
lr 1e-5, weight decay 0.05, clipping 0.1, 1 warm-up epoch, cosine to 5e-6, at most 10 epochs, patience 2.

- Batch size: the paper says 4, the code 8, the paper's timing table 16. We use 8.
- The official `grad_steps=2` does not accumulate gradients; it only changes the learning rate every 2 steps. Kept.
- Differences from the official code: the model's own chat template (Qwen3 thinking off) in place of `[INST]`; nodes
  separated by Wikidata id, not label; LLM in bf16; projector output is the LLM's hidden size; PyG pooling.
- Questions of a batch go through the LLM in groups of similar length (`group_by_length`), which cut a step from 1.63 to
  0.96 s. The GNN still sees the whole batch, and loss and gradients equal the plain version (tested).
- Long texts are cut at 512 tokens and nodes are listed before edges, so large graphs lose their edges and some
  answers. This is the method's behavior; not changed, so that the baseline stays faithful.
- The official code may sample at test time (Llama 2's generation defaults). `generate` here is greedy; to be
  settled with the metrics.

## 7. Next steps

1. Finish the training described in section 1.
2. Plan the evaluation metrics with the user, then evaluate `best.pt` on the test split.
3. Possibly Llama-3.2-3B-Instruct: needs `HF_TOKEN` with access, then `train.py --llm llama3.2-3b`.

## 8. Session log

- **2027-01-02**: created these notes (`evolve-rep-app/NOTES.md` was empty and now points here). Added embedding,
  retrieval, model, training and tests. Found that the pcst-fast binary is broken under NumPy 2: the first retrieval
  was garbage (354 edges on 1.8 nodes on average) although the comparison with the official function passed, since
  both use that library. Rebuilt from source, added known-answer tests, redid the retrieval before pushing anything.
