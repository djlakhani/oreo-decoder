"""The vectorized retrieval must return what the official function returns.

Run with: .venv/bin/python -m pytest evolve-rep-app/methods/g_retriever/test_retrieve.py
"""
import csv
import io
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest
import torch
from pcst_fast import pcst_fast
from torch_geometric.data import Data

from config import GRAPH_DIR, PCST_DIR
from official_retrieval import retrieval_via_pcst
from retrieve import Embeddings, describe, select, similarities


def test_pcst_library_known_answer():
    """Published pcst-fast binaries return [0 0 0] and [1 1] here under NumPy 2."""
    vertices, edges = pcst_fast(np.array([[0, 1], [1, 2], [2, 3]]), np.array([1.0, 0, 5, 0]), np.full(3, 0.5), -1, 1, "gw", 0)
    assert sorted(vertices) == [0, 1, 2] and sorted(edges) == [0, 1]


def test_known_subgraph():
    """Star around node 0: the two nodes with prizes are joined through the center, nothing else is taken."""
    node_sim, edge_sim = torch.tensor([0.1, 0.9, 0.0, 0.8, 0.0]), torch.tensor([0.5, 0.1, 0.4, 0.1])
    nodes, edges = select(node_sim, edge_sim, np.array([0, 0, 3, 0]), np.array([1, 2, 0, 4]), 3, 2, 0.5)
    assert nodes.tolist() == [0, 1, 3] and sorted(edges) == [0, 2]


def check_connected(nodes, edges, src, dst):
    """The selected subgraph is connected and has no repeated edge."""
    assert len(set(edges.tolist())) == len(edges)
    graph = nx.Graph()
    graph.add_nodes_from(nodes.tolist())
    graph.add_edges_from(zip(src[edges].tolist(), dst[edges].tolist()))
    assert nx.is_connected(graph)


def compare(q, x, relation_x, relation, src, dst, node_text, edge_text, sims=None):
    """Official result against ours, for one graph."""
    graph = Data(x=x, edge_index=torch.tensor(np.stack([src, dst])).long(), edge_attr=relation_x[relation], num_nodes=len(x))
    nodes_table = pd.DataFrame({"node_id": np.arange(len(x)), "node_attr": node_text})
    edges_table = pd.DataFrame({"src": src, "edge_attr": edge_text, "dst": dst})
    official, desc = retrieval_via_pcst(graph, q, nodes_table, edges_table, topk=3, topk_e=5, cost_e=0.5)
    cos = torch.nn.CosineSimilarity(dim=-1)
    node_sim, edge_sim = sims or (cos(q, x), cos(q, relation_x[relation]))
    nodes, edges = select(node_sim, edge_sim, src, dst, 3, 5, 0.5)
    assert describe(nodes, node_text, edges, src, edge_text, dst) == desc
    check_connected(nodes, edges, src, dst)
    place = np.full(len(x), -1)
    place[nodes] = np.arange(len(nodes))
    assert np.array_equal(np.stack([place[src[edges]], place[dst[edges]]]), official.edge_index.numpy())
    assert torch.equal(x[nodes], official.x) and torch.equal(relation_x[relation[edges]], official.edge_attr)


@pytest.mark.parametrize("seed", range(60))
def test_random_graphs(seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n, m, r = rng.integers(2, 60), rng.integers(1, 200), rng.integers(1, 12)
    src, dst = rng.integers(0, n, m), rng.integers(0, n, m)
    relation = rng.integers(0, r, m)
    node_text = [f'n{i}, "x"' if i % 3 else f"é{i}" for i in range(n)]
    compare(torch.randn(16), torch.randn(n, 16), torch.randn(r, 16), relation, src, dst, node_text, [f"r{k}" for k in relation])


def real_batch(job):
    torch.set_num_threads(1)
    emb, (path, group, count) = Embeddings(), job
    table = pq.ParquetFile(path).read_row_group(group)
    size = np.array([len(s) for s in table["src"]])
    picks = np.argsort(size)[np.linspace(0, len(size) - 1, count).astype(int)]  # from the smallest to the largest
    for i in dict.fromkeys(picks.tolist()):
        row = {name: table[name][i].as_py() for name in table.column_names}
        node_entity, relation, src, dst = (np.array(row[k]) for k in ("node_entity", "edge_relation", "src", "dst"))
        sims = similarities(emb, row["id"], node_entity, relation)
        compare(emb.question(row["id"]), emb.nodes(node_entity), emb.relations, relation, src, dst,
                row["node_attr"], row["edge_attr"], sims)
    return len(set(picks.tolist())), int(size[picks].max())


@pytest.mark.skipif(not (PCST_DIR / "embeddings" / "entities.npy").exists(), reason="run embed.py first")
def test_real_graphs():
    files = [*sorted((GRAPH_DIR / "graphs").glob("train-*.parquet"))[2:16:2], GRAPH_DIR / "graphs" / "test-000.parquet"]
    with ProcessPoolExecutor(8) as pool:
        done = list(pool.map(real_batch, [(path, 0, 30) for path in files]))
    print(done)
    assert sum(n for n, _ in done) >= 200 and max(size for _, size in done) > 10000


def test_text_matches_pandas():
    nodes, text = np.arange(3), ['a "b"', "c,d", "e\nf"]
    frame = pd.DataFrame({"node_id": nodes, "node_attr": text}).to_csv(index=False)
    ours = describe(nodes, text, np.array([], int), [], [], [])
    assert ours == frame + "\nsrc,edge_attr,dst\n"
    assert list(csv.reader(io.StringIO(ours)))[2] == ["1", "c,d"]
