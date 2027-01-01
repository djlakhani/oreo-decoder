"""Write README.md into the one-hop dataset and its G-Retriever export: how they were built, and statistics.

All numbers are computed from the built files. Run after build_onehop.py and export_data.py:
.venv/bin/python evolve-rep-app/data/gtsqa/write_notes.py
"""
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from onehop import ONEHOP_DIR, SPLITS, graph_files, load_questions, load_vocab, read_graphs

EXPORT_DIR = ONEHOP_DIR.with_name("gtsqa-1hop-gretriever")


def measure(path) -> list[tuple]:
    """Per graph: id, edges into a seed, edges out of a seed, distinct relations."""
    code = {key: i for i, key in enumerate(load_vocab("entities")[0])}
    seeds = {q["id"]: [code[s] for s in q["seed_ids"]] for q in load_questions()}
    return [(key, int(np.isin(e[:, 2], seeds[key]).sum()), int(np.isin(e[:, 0], seeds[key]).sum()), len(np.unique(e[:, 1])))
            for key, e in read_graphs(path)]


def table(header, rows) -> str:
    line = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([line(header), line(["---"] * len(header)), *map(line, rows)])


def spread(values) -> list[str]:
    v = np.asarray(values)
    return [f"{v.mean():,.1f}", *(f"{x:,.0f}" for x in (np.median(v), *np.percentile(v, [25, 75, 95]), v.min(), v.max()))]


def statistics() -> str:
    questions = load_questions()
    with ProcessPoolExecutor(12) as pool:
        files = [path for split in SPLITS for path in graph_files(split)]
        measured = {row[0]: row[1:] for part in pool.map(measure, files) for row in part}
    for q in questions:
        q["incoming"], q["outgoing"], q["relations"] = measured[q["id"]]
        q["seeds"], q["answers"] = len(q["seed_ids"]), len(q["answer_ids"])
    rows_of = {s: [q for q in questions if q["split"] == s] for s in SPLITS}
    parts = ["### Size of the one-hop subgraphs, per question\n"]
    rows = []
    for label, key in (("edges", "n_edges"), ("edges into a seed", "incoming"), ("edges out of a seed", "outgoing"),
                       ("entities", "n_entities"), ("distinct relations", "relations")):
        rows += [[label, s, *spread([q[key] for q in rows_of[s]])] for s in SPLITS]
    parts.append(table(["", "split", "mean", "median", "25th pct", "75th pct", "95th pct", "min", "max"], rows))
    parts.append("\nAn edge between two seeds counts as both incoming and outgoing.\n\n### Questions\n")
    share = lambda s, test: f"{100 * np.mean([test(q) for q in rows_of[s]]):.1f}%"
    facts = [["questions", *(f"{len(rows_of[s]):,}" for s in SPLITS)],
             ["edges in total", *(f"{sum(q['n_edges'] for q in rows_of[s]):,}" for s in SPLITS)],
             ["mean seeds", *(f"{np.mean([q['seeds'] for q in rows_of[s]]):.2f}" for s in SPLITS)],
             ["mean answers", *(f"{np.mean([q['answers'] for q in rows_of[s]]):.2f}" for s in SPLITS)],
             ["more than one answer", *(share(s, lambda q: q["answers"] > 1) for s in SPLITS)],
             ["redundant seeds", *(share(s, lambda q: q["redundant"]) for s in SPLITS)],
             ["all gold edges in the subgraph", *(share(s, lambda q: not q["flag_missing_gold"]) for s in SPLITS)]]
    facts += [[f"`{flag}`", *(sum(q[flag] for q in rows_of[s]) for s in SPLITS)]
              for flag in questions[0] if flag.startswith("flag_")]
    kinds = {s: Counter(q["graph_isomorphism"] for q in rows_of[s]) for s in SPLITS}
    facts += [[f"graph type `{k}`", *(f"{kinds[s][k]:,}" for s in SPLITS)] for k in sorted(set().union(*kinds.values()), key=len)]
    parts.append(table(["", *SPLITS], facts))
    parts.append("\nGraph type: one `(1)` per seed, each one hop from the answer. "
                 "Type `(1)(1)(1)(1)` occurs only in test, by design of GTSQA.")
    return "\n".join(parts)


def main():
    manifest = json.loads((ONEHOP_DIR / "manifest.json").read_text())
    source, counts = manifest["source"], manifest["counts"]
    stats = statistics()
    rules = "\n".join(f"- {rule}" for rule in manifest["rules"])
    (ONEHOP_DIR / "README.md").write_text(f"""# GTSQA one-hop subgraphs

One-hop questions of GTSQA. Each question's graph is its **one-hop subgraph**: every incoming and outgoing
edge of its seed entities, and nothing else. Edges between two non-seed neighbours are not included.
This is the main dataset, for use by every method.

## How it was built

Source: `{source['dataset']}`, revision `{source['revision']}` ({source['license']}), stored in `raw/gtsqa`.
Code: `evolve-rep-app/data/gtsqa/build_onehop.py` at commit `{manifest['code_commit']}`.

{rules}

The edges come from the official question graphs, which the GTSQA authors pruned to about 30,000 edges.
"Every edge" therefore means every seed edge in the official graph; popular entities can have more in Wikidata.

## Statistics

These describe the one-hop subgraphs stored here, **not** the original GTSQA graphs.
In total: {counts['entities']:,} distinct entities and {counts['relations']:,} distinct relations.

{stats}

## Files

- `questions.parquet`: questions, seeds, answers, gold triples, split and flags
- `graphs/<split>-*.parquet`: question id, and head, relation and tail codes
- `entities.parquet`, `relations.parquet`: code, Wikidata id, label
- `manifest.json`: source, rules, counts and SHA-256 of each Parquet file

Load with `evolve-rep-app/data/gtsqa/onehop.py`.
""")
    export = json.loads((EXPORT_DIR / "manifest.json").read_text())["counts"]
    (EXPORT_DIR / "README.md").write_text(f"""# GTSQA one-hop subgraphs, G-Retriever format

The same questions, splits and edges as `{ONEHOP_DIR.name}`, written as G-Retriever's textual graphs.
See that dataset's README for how the subgraphs were built.

## How it was built

Code: `evolve-rep-app/methods/g_retriever/export_data.py`, reading only `{ONEHOP_DIR.name}`
(built at commit `{manifest['code_commit']}`).

- Nodes: `node_id`, `node_attr` (lowercased label). Edges: `src`, `edge_attr` (relation label), `dst`.
- Answers (`label` in `questions.parquet`): lowercased and joined with `|`.
- Difference from the official code: nodes are told apart by Wikidata id, not by lowercased label. {export['graphs_with_shared_labels']:,} of
  {export['questions']:,} graphs contain entities that the official code would have merged.
- `node_entity` and `edge_relation` are codes into `{ONEHOP_DIR.name}/entities.parquet` and `relations.parquet`.
- No embeddings are stored. Each distinct label is to be embedded once and looked up by code.
- No retrieval has been applied: these are the full one-hop subgraphs, before G-Retriever selects a part of them.

## Statistics

Identical to `{ONEHOP_DIR.name}`, since the edges are the same. They describe the one-hop subgraphs,
**not** the original GTSQA graphs.

{stats}
""")


if __name__ == "__main__":
    main()
