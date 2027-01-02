"""Export the one-hop GTSQA dataset in G-Retriever's textual graph format.

Columns follow src/dataset/preprocess/webqsp.py of the official code: nodes have node_id and node_attr
(lowercased label), edges have src, edge_attr and dst, answers are lowercased and joined with "|".
Differences: nodes are told apart by Wikidata id, not by lowercased label, and everything is in Parquet.
`node_entity` and `edge_relation` are codes into the vocabulary, for looking up shared embeddings.

Run with: .venv/bin/python evolve-rep-app/methods/g_retriever/export_data.py
"""
from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data" / "gtsqa"))
from onehop import ONEHOP_DIR, SPLITS, graph_files, load_questions, load_vocab, read_graphs  # noqa: E402

OUT_DIR = ONEHOP_DIR.with_name("gtsqa-1hop-gretriever")


def text_graph(edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Entity code of each node, in order of first appearance, and edges as node positions (src, dst)."""
    codes, first, inverse = np.unique(edges[:, [0, 2]], return_index=True, return_inverse=True)
    order = np.argsort(first)
    rank = np.empty(len(order), np.int32)
    rank[order] = np.arange(len(order))
    return codes[order], rank[inverse].reshape(-1, 2)


def nested(arrays: list, kind: pa.DataType) -> pa.ListArray:
    offsets = pa.array(np.r_[0, np.cumsum([len(a) for a in arrays])], pa.int32())
    return pa.ListArray.from_arrays(offsets, pa.array(np.concatenate(arrays), kind))


def export_file(path: Path, out: Path) -> dict:
    entity_text = pa.array([label.lower() for label in load_vocab("entities")[1]], pa.string())
    relation_text = pa.array(load_vocab("relations")[1], pa.string())
    ids, nodes, relations, ends, merged = [], [], [], [], 0
    for key, edges in read_graphs(path):
        node, end = text_graph(edges)
        ids.append(key)
        nodes.append(node)
        relations.append(edges[:, 1])
        ends.append(end)
        merged += len(entity_text.take(pa.array(node)).unique()) < len(node)
    node_entity, edge_relation = nested(nodes, pa.int32()), nested(relations, pa.int32())
    text = lambda codes, words: pa.ListArray.from_arrays(codes.offsets, words.take(codes.values))
    table = pa.table({
        "id": pa.array(ids, pa.int64()),
        "node_id": nested([np.arange(len(n)) for n in nodes], pa.int32()),
        "node_attr": text(node_entity, entity_text),
        "node_entity": node_entity,
        "src": nested([e[:, 0] for e in ends], pa.int32()),
        "edge_attr": text(edge_relation, relation_text),
        "dst": nested([e[:, 1] for e in ends], pa.int32()),
        "edge_relation": edge_relation,
    })
    pq.write_table(table, out / "graphs" / path.name, compression="zstd", row_group_size=128)
    return {"questions": len(ids), "edges": sum(map(len, relations)), "graphs_with_shared_labels": merged}


def main():
    temporary = OUT_DIR.with_name(OUT_DIR.name + ".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    (temporary / "graphs").mkdir(parents=True)
    rows = [{"id": q["id"], "split": q["split"], "question": q["question"],
             "label": "|".join(q["answer_labels"]).lower()} for q in load_questions()]
    pq.write_table(pa.Table.from_pylist(rows), temporary / "questions.parquet", compression="zstd")
    files = [path for split in SPLITS for path in graph_files(split)]
    with ProcessPoolExecutor(8) as pool:
        counts = list(pool.map(partial(export_file, out=temporary), files))
    totals = {key: sum(c[key] for c in counts) for key in counts[0]}
    source = json.loads((ONEHOP_DIR / "manifest.json").read_text())
    (temporary / "manifest.json").write_text(json.dumps(
        {"built_from": ONEHOP_DIR.name, "dataset_code_commit": source["code_commit"], "counts": totals}, indent=2) + "\n")
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    temporary.rename(OUT_DIR)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
