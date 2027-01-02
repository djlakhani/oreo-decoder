"""Select a small subgraph per question with the prize-collecting Steiner tree (PCST) of G-Retriever.

`select` is the official src/dataset/utils/retrieval.py with the Python loop over edges replaced by arrays;
test_retrieve.py checks that both return the same nodes, edges and text.

Writes PCST_DIR/<split>.parquet: id, node_entity (entity codes), src and dst (positions in node_entity),
edge_relation (relation codes), desc (the text given to the LLM), and what survived of the ground truth.

Run with: .venv/bin/python evolve-rep-app/methods/g_retriever/retrieve.py
"""
from __future__ import annotations

import csv
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from pcst_fast import pcst_fast

from config import GRAPH_DIR, ONEHOP_DIR, PCST_DIR, SPLITS, Config

WORKERS = 8


def select(node_sim: torch.Tensor, edge_sim: torch.Tensor, src: np.ndarray, dst: np.ndarray,
           topk: int, topk_e: int, cost_e: float) -> tuple[np.ndarray, np.ndarray]:
    """Sorted node positions and edge positions (in the official order) of the selected subgraph."""
    c, n_nodes = 0.01, len(node_sim)
    topk = min(topk, n_nodes)
    top = torch.topk(node_sim, topk, largest=True).indices
    n_prizes = torch.zeros_like(node_sim)
    n_prizes[top] = torch.arange(topk, 0, -1).float()

    # Each of the best relations shares one prize among all its edges.
    distinct = edge_sim.unique()
    topk_e = min(topk_e, len(distinct))
    best = torch.topk(distinct, topk_e, largest=True).values
    e_prizes = edge_sim.clone()
    e_prizes[e_prizes < best[-1]] = 0.0
    last = topk_e
    for k in range(topk_e):
        same = e_prizes == best[k]
        value = min((topk_e - k) / same.sum(), last)
        e_prizes[same] = value
        last = value * (1 - c)
    cost_e = min(cost_e, e_prizes.max().item() * (1 - c / 2))

    # An edge worth more than it costs becomes a virtual node carrying the surplus.
    cheap = (e_prizes <= cost_e).numpy()
    real, virtual = np.flatnonzero(cheap), np.flatnonzero(~cheap)
    virtual_ids = n_nodes + np.arange(len(virtual))
    virtual_edges = np.stack([np.stack([src[virtual], virtual_ids], 1),
                              np.stack([virtual_ids, dst[virtual]], 1)], 1).reshape(-1, 2)
    edges = np.concatenate([np.stack([src[real], dst[real]], 1), virtual_edges]).astype(np.int64)
    costs = np.concatenate([(cost_e - e_prizes).numpy()[real], np.zeros(2 * len(virtual))]).astype(np.float64)
    prizes = np.concatenate([n_prizes.numpy(), (e_prizes - cost_e).numpy()[virtual]]).astype(np.float64)
    vertices, chosen = pcst_fast(edges, prizes, costs, -1, 1, "gw", 0)

    kept_edges = np.concatenate([real[chosen[chosen < len(real)]], virtual[vertices[vertices >= n_nodes] - n_nodes]])
    kept_nodes = np.unique(np.concatenate([vertices[vertices < n_nodes], src[kept_edges], dst[kept_edges]]))
    return kept_nodes.astype(np.int64), kept_edges.astype(np.int64)


def describe(nodes, node_text, edges, src, edge_text, dst) -> str:
    """The subgraph as two CSV tables, byte for byte what pandas writes in the official code."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["node_id", "node_attr"])
    writer.writerows((n, node_text[n]) for n in nodes.tolist())
    out.write("\n")
    writer.writerow(["src", "edge_attr", "dst"])
    writer.writerows((src[e], edge_text[e], dst[e]) for e in edges.tolist())
    return out.getvalue()


class Embeddings:
    def __init__(self):
        load = lambda name, **kw: np.load(PCST_DIR / "embeddings" / f"{name}.npy", **kw)
        self.entities, self.entity_text = load("entities", mmap_mode="r"), load("entity_text")
        self.relations = torch.from_numpy(load("relations")).float()
        self.questions = torch.from_numpy(load("questions")).float()
        self.question_row = {int(key): row for row, key in enumerate(load("question_ids"))}

    def nodes(self, codes: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(self.entities[self.entity_text[codes]]).float()

    def question(self, key: int) -> torch.Tensor:
        return self.questions[self.question_row[key]]


def similarities(emb: Embeddings, key: int, node_entity: np.ndarray, edge_relation: np.ndarray):
    """Cosine similarity of the question with every node and edge; equal relations get exactly equal values."""
    q, cos = emb.question(key), torch.nn.CosineSimilarity(dim=-1)
    return cos(q, emb.nodes(node_entity)), cos(q, emb.relations)[torch.from_numpy(edge_relation).long()]


_state: dict = {}


def start_worker():
    torch.set_num_threads(1)
    _state["emb"] = Embeddings()


def process(job) -> dict:
    path, group, truth = job
    config, rows = Config(), []
    for row in pq.ParquetFile(path).read_row_group(group).to_batches():
        column = lambda name, i: row.column(name)[i].values
        for i, key in enumerate(row.column("id").to_pylist()):
            arrays = [column(n, i).to_numpy() for n in ("node_entity", "edge_relation", "src", "dst")]
            node_entity, relation, src, dst = arrays
            node_sim, edge_sim = similarities(_state["emb"], key, node_entity, relation)
            nodes, edges = select(node_sim, edge_sim, src, dst, config.topk_nodes, config.topk_edges, config.edge_cost)
            place = np.full(len(node_entity), -1, np.int32)
            place[nodes] = np.arange(len(nodes))
            answers, gold = truth[key]
            kept = set(node_entity[nodes].tolist())
            triples = set(zip(node_entity[src[edges]].tolist(), relation[edges].tolist(), node_entity[dst[edges]].tolist()))
            rows.append({
                "id": key, "node_entity": node_entity[nodes].tolist(),
                "src": place[src[edges]].tolist(), "dst": place[dst[edges]].tolist(),
                "edge_relation": relation[edges].tolist(),
                "desc": describe(nodes, column("node_attr", i).to_pylist(), edges, src.tolist(),
                                 column("edge_attr", i).to_pylist(), dst.tolist()),
                "full_edges": len(src), "n_answers": len(answers), "answers_kept": sum(a in kept for a in answers),
                "n_gold": len(gold), "gold_kept": sum(t in triples for t in gold),
            })
    return rows


def load_truth() -> dict[int, tuple[list[int], list[tuple]]]:
    """Codes of the answers and gold triples of every question (-1 where an id is not in the vocabulary)."""
    code = {kind: {key: i for i, key in enumerate(pq.read_table(ONEHOP_DIR / f"{kind}.parquet")["wikidata_id"].to_pylist())}
            for kind in ("entities", "relations")}
    e, r = code["entities"], code["relations"]
    table = pq.read_table(ONEHOP_DIR / "questions.parquet", columns=["id", "answer_ids", "gold_triples"])
    return {q["id"]: ([e.get(a, -1) for a in q["answer_ids"]],
                      [(e.get(h, -1), r.get(p, -1), e.get(t, -1)) for h, p, t in q["gold_triples"]])
            for q in table.to_pylist()}


SCHEMA = pa.schema([("id", pa.int64()), ("node_entity", pa.list_(pa.int32())), ("src", pa.list_(pa.int32())),
                    ("dst", pa.list_(pa.int32())), ("edge_relation", pa.list_(pa.int32())), ("desc", pa.string()),
                    *((n, pa.int32()) for n in ("full_edges", "n_answers", "answers_kept", "n_gold", "gold_kept"))])


def main():
    truth, began, summary = load_truth(), time.time(), {}
    with ProcessPoolExecutor(WORKERS, initializer=start_worker) as pool:
        for split in SPLITS:
            jobs = []
            for path in sorted((GRAPH_DIR / "graphs").glob(f"{split}-*.parquet")):
                file = pq.ParquetFile(path)
                for group in range(file.num_row_groups):
                    ids = file.read_row_group(group, columns=["id"])["id"].to_pylist()
                    jobs.append((path, group, {key: truth[key] for key in ids}))
            rows = [row for part in pool.map(process, jobs) for row in part]
            pq.write_table(pa.Table.from_pylist(rows, SCHEMA), PCST_DIR / f"{split}.parquet", compression="zstd")
            get = lambda name: np.array([row[name] for row in rows])
            nodes, edges = (np.array([len(row[n]) for row in rows]) for n in ("node_entity", "src"))
            summary[split] = {
                "questions": len(rows),
                "any_answer_kept": float((get("answers_kept") > 0).mean()),
                "all_answers_kept": float((get("answers_kept") == get("n_answers")).mean()),
                "all_gold_kept": float((get("gold_kept") == get("n_gold")).mean()),
                "nodes_mean": float(nodes.mean()), "nodes_max": int(nodes.max()),
                "edges_mean": float(edges.mean()), "edges_max": int(edges.max()),
            }
            print(split, f"{time.time() - began:.0f}s", json.dumps(summary[split]), flush=True)
    config = Config()
    (PCST_DIR / "manifest.json").write_text(json.dumps({
        "built_from": GRAPH_DIR.name, "topk_nodes": config.topk_nodes, "topk_edges": config.topk_edges,
        "edge_cost": config.edge_cost, "splits": summary}, indent=2) + "\n")


if __name__ == "__main__":
    main()
