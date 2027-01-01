"""Check the built one-hop dataset and its G-Retriever export against the original files.

The sampled graphs are rebuilt here in plain Python, without any code from build_onehop.py.
Run with: .venv/bin/python evolve-rep-app/data/gtsqa/verify_onehop.py
"""
import hashlib
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from onehop import ONEHOP_DIR, SPLITS, WORKSPACE, graph_files, load_questions, load_vocab, read_graphs

RAW_DIR = WORKSPACE / "raw" / "gtsqa" / "gtsqa-with-graphs"
EXPORT_DIR = ONEHOP_DIR.with_name("gtsqa-1hop-gretriever")
ID = re.compile(r"\(([QP]\d+)\)(?:, French)?$")
SAMPLE = 200


def rebuild(path, wanted):
    """Seed edges of the wanted questions, straight from one original file."""
    found = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["id", "seed_entities", "graph"]):
        ids = batch.column("id").to_pylist()
        for i, key in enumerate(ids):
            if key in wanted:
                seeds = {ID.search(s)[1] for s in batch.column("seed_entities")[i].as_py()}
                triples = (tuple(ID.search(x)[1] for x in t) for t in batch.column("graph")[i].as_py())
                found[key] = {t for t in triples if t[0] in seeds or t[2] in seeds}
    return found


def check_file(item, questions, sample):
    """Check every graph of one built file and its export; return sizes and the sampled triples."""
    split, path = item
    (entities, labels), (relations, relation_labels) = load_vocab("entities"), load_vocab("relations")
    code = {key: i for i, key in enumerate(entities)}
    relation_code = {key: i for i, key in enumerate(relations)}
    exported = pq.read_table(EXPORT_DIR / "graphs" / path.name)
    sizes, stored = {}, {}
    for row, (key, edges) in enumerate(read_graphs(path)):
        question = questions[key]
        seeds = [code[s] for s in question["seed_ids"]]
        assert question["split"] == split and key not in sizes
        sizes[key] = len(edges)
        assert len(edges) == question["n_edges"] == len(np.unique(edges, axis=0))
        assert (np.isin(edges[:, 0], seeds) | np.isin(edges[:, 2], seeds)).all()
        gold = {(code[h], relation_code[r], code[t]) for h, r, t in question["gold_triples"]}
        gold_relations = np.isin(edges[:, 1], [r for _, r, _ in gold])
        assert question["flag_missing_gold"] == (not gold <= set(map(tuple, edges[gold_relations].tolist())))
        answers = [code[a] for a in question["answer_ids"]]
        assert question["flag_missing_answer"] == (not np.isin(answers, edges[:, [0, 2]]).all())
        assert question["answer_labels"] == [labels[a] for a in answers]
        # the export holds the same edges, in the same order
        column = lambda name: exported[name][row].values
        node = column("node_entity").to_numpy()
        assert exported["id"][row].as_py() == key
        assert (node[column("src").to_numpy()] == edges[:, 0]).all() and (node[column("dst").to_numpy()] == edges[:, 2]).all()
        assert (column("edge_relation").to_numpy() == edges[:, 1]).all()
        if key in sample:
            stored[key] = {(entities[h], relations[r], entities[t]) for h, r, t in edges.tolist()}
            assert column("node_attr").to_pylist() == [labels[n].lower() for n in node]
            assert column("edge_attr").to_pylist() == [relation_labels[r] for r in edges[:, 1]]
    return sizes, stored


def main():
    questions = {q["id"]: q for q in load_questions()}
    sample = set(random.Random(1).sample(sorted(questions), SAMPLE))
    files = [(split, path) for split in SPLITS for path in graph_files(split)]
    with ProcessPoolExecutor(12) as pool:
        rebuilding = pool.map(partial(rebuild, wanted=sample), sorted(RAW_DIR.glob("*.parquet")))
        checked = list(pool.map(partial(check_file, questions=questions, sample=sample), files))
        rebuilt = {key: triples for part in rebuilding for key, triples in part.items()}
    assert sum(len(sizes) for sizes, _ in checked) == len(questions)
    assert {key for sizes, _ in checked for key in sizes} == questions.keys()
    print(f"ok {len(questions):,} graphs: unique edges, all touching a seed, flags right, export identical")
    stored = {key: triples for _, part in checked for key, triples in part.items()}
    assert rebuilt == stored and len(stored) == SAMPLE
    print(f"ok {SAMPLE} random graphs match a separate rebuild from the original files")

    by_split = {s: [q for q in questions.values() if q["split"] == s] for s in SPLITS}
    answers = {s: {a for q in rows for a in q["answer_ids"]} for s, rows in by_split.items()}
    assert len(by_split["test"]) == 521 and len(by_split["train"]) + len(by_split["val"]) == 17776
    assert len(by_split["val"]) == 1000 and not answers["train"] & answers["val"]
    print("ok split sizes; validation and training share no answers")

    for name, expected in json.loads((ONEHOP_DIR / "manifest.json").read_text())["sha256"].items():
        assert hashlib.sha256((ONEHOP_DIR / name).read_bytes()).hexdigest() == expected, name
    print("ok checksums")
    print("answers containing '|':", sum("|" in a for q in questions.values() for a in q["answer_labels"]))
    for split, rows in by_split.items():
        full = 100 * np.mean([not q["flag_missing_gold"] for q in rows])
        print(f"{split}: all gold edges present {full:.1f}%, redundant seeds {100 * np.mean([q['redundant'] for q in rows]):.1f}%")


if __name__ == "__main__":
    main()
