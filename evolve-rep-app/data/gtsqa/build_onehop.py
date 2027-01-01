"""Build the cleaned one-hop GTSQA dataset from the original files.

Keeps the questions with n_hops == 1 and, for each, every edge of its official graph that has a seed
entity as head or tail. Problems are flagged in questions.parquet, never silently dropped.

Run with: .venv/bin/python evolve-rep-app/data/gtsqa/build_onehop.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import unicodedata
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data-inspection"))
from gtsqa_data import Graph, split_label  # noqa: E402

from onehop import ONEHOP_DIR, SPLITS, WORKSPACE  # noqa: E402

RAW_DIR = WORKSPACE / "raw" / "gtsqa" / "gtsqa-with-graphs"
SOURCE = {"dataset": "Graphcore/GTSQA", "revision": "21dfffc27e239f8b30f7c680c69c54d7a7d28420", "license": "CC BY 4.0"}
VAL_SIZE, VAL_SEED, MAX_VAL_GROUP = 1000, 0, 20
EMBEDDED_ID = re.compile(r"^(.*?) \((Q\d+)\)")
RULES = [
    "questions with n_hops == 1",
    "edges of the official question graph whose head or tail is a seed entity, original direction kept",
    "entities and relations identified by Wikidata id; exact duplicate triples removed",
    "labels: Unicode NFC, runs of whitespace become one space; the id is used only where no graph names it",
    "ground truth: all_answers_wikikg2 and full_answer_subgraph_wikikg2, repeats removed",
    "problems flagged, not dropped; missing gold edges not added back",
    f"validation: {VAL_SIZE} training questions sharing no answer with the rest (seed {VAL_SEED}); "
    f"groups of more than {MAX_VAL_GROUP} questions linked by answers stay in train",
]


# ---------------------------------------------------------------- cleaning

def clean_label(label: str, key: str) -> str:
    return " ".join(unicodedata.normalize("NFC", label).split()) or key


def parse_seed(text: str) -> tuple[str, str, bool]:
    """Id, label, and whether the text was malformed: one seed reads "Louis Castex (Q3261445), French"."""
    key, label = split_label(text)
    if key != text:
        return key, label, False
    match = EMBEDDED_ID.match(text)
    if not match:
        raise ValueError(f"No Wikidata id in seed entity {text!r}")
    return match[2], match[1], True


def seed_graph(flat: pa.Array, seeds: list[str]) -> Graph:
    """Unique edges touching a seed. `flat` is head, relation, tail, head, relation, tail, ..."""
    encoded = pc.dictionary_encode(flat)
    touches = np.zeros(len(encoded.dictionary), bool)
    for seed in seeds:
        touches |= pc.ends_with(encoded.dictionary, f" ({seed})").to_numpy(zero_copy_only=False)
    codes = encoded.indices.to_numpy(zero_copy_only=False).reshape(-1, 3)
    kept = codes[touches[codes[:, 0]] | touches[codes[:, 2]]]
    return Graph(encoded.dictionary.take(pa.array(kept.ravel())))


def clean_question(row: dict, flat: pa.Array) -> tuple[dict, Graph, dict[str, str]]:
    """The cleaned question, its one-hop graph, and labels for every id they mention."""
    parsed = [parse_seed(text) for text in row["seed_entities"]]
    seeds = list(dict.fromkeys(key for key, _, _ in parsed))
    graph = seed_graph(flat, seeds)
    answers = list(dict.fromkeys(row["all_answers_wikikg2"]))
    gold = list(dict.fromkeys(map(tuple, row["full_answer_subgraph_wikikg2"])))

    labels = {key: clean_label(label, key) for key, label in graph.names.items()}
    for key, label, _ in parsed:
        labels.setdefault(key, clean_label(label, key))
    for text in [row["answer_node"], *(x for t in row["answer_subgraph"] for x in t)]:
        key, label = split_label(text)
        labels.setdefault(key, clean_label(label, key))
    missing = {x for t in gold for x in t} | set(answers)
    missing -= labels.keys()
    if missing:  # outside the one-hop graph, but usually named in the full one
        for text in pc.unique(flat).to_pylist():
            key, label = split_label(text)
            if key in missing:
                labels[key] = clean_label(label, key)
    for key in missing:
        labels.setdefault(key, key)

    present = [t in graph.triples for t in gold]
    question = {
        "id": row["id"], "question": clean_label(row["question"], ""),
        "paraphrased_question": row["paraphrased_question"],
        "seed_ids": seeds, "seed_labels": [labels[s] for s in seeds],
        "answer_ids": answers, "answer_labels": [labels[a] for a in answers],
        "gold_triples": [list(t) for t in gold],
        "graph_isomorphism": row["graph_isomorphism"], "test_type": row["test_type"], "redundant": row["redundant"],
        "sparql_query": row["sparql_query"],
        "n_edges": len(graph.head), "n_entities": len(graph.nodes),
        "gold_in_graph": sum(present),
        "flag_missing_gold": not all(present),
        "flag_missing_answer": any(a not in graph.index for a in answers),
        "flag_missing_seed": any(s not in graph.index for s in seeds),
        "flag_empty_graph": len(graph.head) == 0,
        "flag_seed_repaired": any(repaired for _, _, repaired in parsed),
    }
    return question, graph, labels


# ---------------------------------------------------------------- validation split

def pick_validation(answers_of: dict[int, list[str]], size: int = VAL_SIZE, seed: int = VAL_SEED,
                    max_group: int = MAX_VAL_GROUP) -> set[int]:
    """Question ids for validation. Questions linked by a shared answer are never separated."""
    parent: dict[str, str] = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for answers in answers_of.values():
        for other in answers[1:]:
            parent[find(other)] = find(answers[0])
    groups = defaultdict(list)
    for key in sorted(answers_of):
        groups[find(answers_of[key][0])].append(key)
    ordered = sorted(groups.values())
    random.Random(seed).shuffle(ordered)
    chosen: set[int] = set()
    for group in ordered:
        if len(group) <= max_group and len(chosen) + len(group) <= size:
            chosen.update(group)
    return chosen


# ---------------------------------------------------------------- files

def merge_labels(parts: list[dict[str, str]]) -> dict[str, str]:
    """First real label of every id; an id stands in for its label only if no part names it."""
    labels: dict[str, str] = {}
    for names in parts:
        for key, label in names.items():
            if labels.get(key, key) == key:
                labels[key] = label
    return labels


def process_file(path: Path) -> tuple[list[dict], list[np.ndarray], list[str], dict[str, str]]:
    """Clean one original file. Edges hold positions in the returned id list."""
    questions, edges, code, labels = [], [], {}, {}
    encode = lambda keys: np.array([code.setdefault(k, len(code)) for k in keys], dtype=np.int32)
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
        graphs = batch.column("graph")
        for i, row in enumerate(batch.drop_columns(["graph"]).to_pylist()):
            if row["n_hops"] != 1:
                continue
            question, graph, names = clean_question(row, graphs[i].values.flatten())
            nodes, relations = encode(graph.nodes), encode(graph.relations)
            edges.append(np.stack([nodes[graph.head], relations[graph.relation], nodes[graph.tail]], axis=1))
            questions.append(question)
            encode(names)
            for key, label in names.items():
                if labels.get(key, key) == key:
                    labels[key] = label
    return questions, edges, list(code), labels


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str:
    here = Path(__file__).parent
    run = lambda *args: subprocess.run(["git", "-C", here, *args], capture_output=True, text=True, check=True).stdout.strip()
    return run("rev-parse", "HEAD") + ("-dirty" if run("status", "--porcelain", "--", ".") else "")


def write_graphs(path: Path, ids: list[int], edges: list[np.ndarray]):
    offsets = pa.array(np.r_[0, np.cumsum([len(e) for e in edges])], pa.int32())
    flat = np.concatenate(edges)
    columns = {name: pa.ListArray.from_arrays(offsets, pa.array(flat[:, i], pa.int32()))
               for i, name in enumerate(("head", "relation", "tail"))}
    pq.write_table(pa.table({"id": pa.array(ids, pa.int64()), **columns}), path, compression="zstd", row_group_size=256)


def build(raw: Path, out: Path, workers: int):
    files = sorted(raw.glob("*.parquet"))
    temporary = out.with_name(out.name + ".partial")
    shutil.rmtree(temporary, ignore_errors=True)
    (temporary / "graphs").mkdir(parents=True)
    results = []
    with ProcessPoolExecutor(workers) as pool:
        for path, result in zip(files, pool.map(process_file, files)):
            results.append(result)
            print(f"{path.name}: {len(result[0]):,} one-hop questions", flush=True)

    # One numbering for all files, ordered by Wikidata id so that it does not depend on file order.
    labels = merge_labels([names for _, _, _, names in results])
    vocab, code = {}, {}
    for kind, letter in (("entities", "Q"), ("relations", "P")):
        vocab[kind] = sorted((k for k in labels if k[0] == letter), key=lambda k: int(k[1:]))
        code.update({k: i for i, k in enumerate(vocab[kind])})
        pq.write_table(pa.table({"code": pa.array(range(len(vocab[kind])), pa.int32()), "wikidata_id": vocab[kind],
                                 "label": [labels[k] for k in vocab[kind]]}), temporary / f"{kind}.parquet", compression="zstd")

    train_answers = {q["id"]: q["answer_ids"] for path, r in zip(files, results) if path.name.startswith("train")
                     for q in r[0]}
    validation = pick_validation(train_answers)
    questions = []
    for number, (path, (rows, edges, keys, _)) in enumerate(zip(files, results)):
        recode = np.array([code[k] for k in keys], dtype=np.int32)
        parts = defaultdict(list)
        for question, edge in zip(rows, edges):
            official = "test" if path.name.startswith("test") else "train"
            question["split"] = "val" if question["id"] in validation else official
            question["seed_labels"] = [labels[k] for k in question["seed_ids"]]
            question["answer_labels"] = [labels[k] for k in question["answer_ids"]]
            questions.append(question)
            edge = recode[edge]
            parts[question["split"]].append((question["id"], edge[np.lexsort(edge.T[::-1])]))
        for split, items in parts.items():
            write_graphs(temporary / "graphs" / f"{split}-{number:03d}.parquet", *map(list, zip(*items)))
    questions.sort(key=lambda q: (SPLITS.index(q["split"]), q["id"]))
    pq.write_table(pa.Table.from_pylist(questions), temporary / "questions.parquet", compression="zstd")

    report = summarize(questions)
    report["entities"], report["relations"] = len(vocab["entities"]), len(vocab["relations"])
    report["labels_missing"] = sum(labels[k] == k for k in labels)
    checksums = {str(p.relative_to(temporary)): sha256(p) for p in sorted(temporary.rglob("*.parquet"))}
    manifest = {"source": SOURCE, "code_commit": git_commit(), "rules": RULES, "counts": report, "sha256": checksums}
    (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.rmtree(out, ignore_errors=True)
    temporary.rename(out)
    print(json.dumps(report, indent=2))


def summarize(questions: list[dict]) -> dict:
    report = {}
    for split in SPLITS:
        rows = [q for q in questions if q["split"] == split]
        edges = np.array([q["n_edges"] for q in rows])
        report[split] = {
            "questions": len(rows), "edges_total": int(edges.sum()), "edges_mean": round(float(edges.mean()), 1),
            "edges_median": float(np.median(edges)), "edges_max": int(edges.max()),
            **{flag: sum(q[flag] for q in rows) for flag in rows[0] if flag.startswith("flag_")},
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", type=Path, default=RAW_DIR)
    parser.add_argument("--out", type=Path, default=ONEHOP_DIR)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    build(args.raw, args.out, args.workers)
