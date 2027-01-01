"""Load, measure and draw MintQA-Ti questions with their subgraphs.

Two downloads are joined:
  Sp1der/MintQA-Ti  question, seed entity, answer and subgraph, but no hop count
  probejie/MINTQA   (config "ti") hop count, gold triples and new/old label of each hop
The number in a MintQA-Ti id ("MINTQA-TI-1375") is the row number in MINTQA.

Subgraphs hold plain labels without Wikidata ids, so different entities with one label are one node.
"""
from __future__ import annotations

import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

import gtsqa_data
import kg_data
from gtsqa_data import Graph, Record

DATASETS = Path(__file__).resolve().parents[3] / "datasets"
GRAPH_DIR = DATASETS / "MintQA-Ti" / "data"
STATS_FILE = DATASETS / "MintQA-Ti" / "graph_stats_1_2_hop.csv"


def load_questions() -> list[dict]:
    """All 10,479 questions; `number` is the row number used in the subgraph ids."""
    files = sorted((DATASETS / "MINTQA" / "data" / "ti").glob("*.parquet"))
    rows = [row for file in files for row in pq.read_table(file).to_pylist()]
    return [{**row, "number": i} for i, row in enumerate(rows)]


def to_record(question: dict, seeds: list[str], answers: list[str], graph: Graph, split: str = "") -> Record:
    """A GTSQA record, so that its statistics and drawing code can be reused."""
    return Record({
        "id": question["number"], "question": question["question"], "n_hops": question["num_hops"],
        "seed_entities": seeds, "answer_node": answers[0], "all_answers_wikikg2": answers,
        "answer_subgraph": question["triple"], "full_answer_subgraph_wikikg2": [],
        "graph_isomorphism": f"({question['num_hops']})", "type": question["type"], "split": split}, graph)


def iter_records(questions: list[dict], files: list[Path] | None = None):
    """Stream the given questions with their subgraphs from the downloaded shards."""
    wanted = {q["number"]: q for q in questions}
    for file in files or sorted(GRAPH_DIR.glob("*.parquet")):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=16):
            numbers = [int(i.rsplit("-", 1)[1]) for i in batch["id"].to_pylist()]
            for i, number in enumerate(numbers):
                if number in wanted:
                    question = wanted[number]
                    if batch["question"][i].as_py() != question["question"]:
                        raise ValueError(f"question {number} differs between the two downloads")
                    yield to_record(question, batch["q_entity"][i].as_py(), batch["answer"][i].as_py(),
                                    Graph(batch["graph"][i].values.flatten()), file.name.split("-")[0])


# ---------------------------------------------------------------- statistics

def graph_stats(record: Record) -> dict:
    graph = record.graph
    seeds = [graph.index[s] for s in dict.fromkeys(record.seeds) if s in graph.index]
    out, into = np.isin(graph.head, seeds), np.isin(graph.tail, seeds)
    touching = out | into  # a self-loop at the seed is one edge
    distance, _ = graph.search(record.seeds)
    gold = set(record.gold)
    return {
        "id": record.id, "split": record.row["split"], "n_hops": record.n_hops,
        "entities": 2 * graph.raw_edges, "unique_entities": len(graph.nodes),
        "relations": graph.raw_edges, "unique_relations": len(graph.relations),
        "seed_edges": int(touching.sum()), "seed_edges_in": int(into.sum()), "seed_edges_out": int(out.sum()),
        "seed_unique_relations": len(np.unique(graph.relation[touching])),
        "duplicate_edges": graph.raw_edges - len(graph.head), "self_loops": int((graph.head == graph.tail).sum()),
        "within_1_hop": int((distance == 1).sum()), "within_2_hops": int(((distance > 0) & (distance <= 2)).sum()),
        "unreachable": int((distance < 0).sum()), "seeds": len(record.seeds), "seeds_in_graph": len(seeds),
        "gold_edges": len(gold), "gold_edges_in_graph": len(gold & graph.triples),
        "answer_in_graph": int(any(a in graph.index for a in record.answers)),
    }


def _file_stats(job: tuple[Path, list[dict]]) -> list[dict]:
    file, questions = job
    return [graph_stats(record) for record in iter_records(questions, [file])]


def load_graph_stats(hops=(1, 2), refresh: bool = False) -> list[dict]:
    """One row per subgraph with these hop counts, cached as a CSV."""
    if refresh or not STATS_FILE.exists():
        questions = [q for q in load_questions() if q["num_hops"] in hops]
        by_number, jobs = {q["number"]: q for q in questions}, []
        for file in sorted(GRAPH_DIR.glob("*.parquet")):
            numbers = [int(i.rsplit("-", 1)[1]) for i in pq.read_table(file, columns=["id"])["id"].to_pylist()]
            present = [by_number[n] for n in numbers if n in by_number]
            if present:
                jobs.append((file, present))
        with ProcessPoolExecutor(5) as pool:
            rows = sorted((r for part in pool.map(_file_stats, jobs) for r in part), key=lambda r: r["id"])
        missing = set(by_number) - {r["id"] for r in rows}
        if missing or len(rows) != len(by_number):
            raise ValueError(f"{len(missing)} questions have no subgraph in {GRAPH_DIR}")
        with STATS_FILE.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    with STATS_FILE.open() as handle:
        return [{k: v if k == "split" else int(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def mode(values) -> tuple[int, int, int]:
    """Most frequent value (smallest if tied), how often it occurs, and how many values tie."""
    counts = Counter(int(v) for v in values)
    top = max(counts.values())
    tied = [v for v, n in counts.items() if n == top]
    return min(tied), top, len(tied)


# ---------------------------------------------------------------- close-up around the seed

def close_up_edges(record: Record, limit: int = 100, seed: int = 0) -> list[tuple[str, str, str]]:
    """At most `limit` edges: gold edges, then edges at the seeds, then edges at their direct neighbours.

    Within each step edges are dealt out one per (entity, relation, direction) in turn, so that a
    frequent relation or a well-connected neighbour does not crowd out the others."""
    graph, rng = record.graph, np.random.default_rng(seed)
    head, tail = graph.head, graph.tail
    in_graph = graph.triples
    chosen = dict.fromkeys([t for t in record.gold if t in in_graph][:limit])
    seeds = np.array([graph.index[s] for s in dict.fromkeys(record.seeds) if s in graph.index], dtype=int)
    at_seed = np.isin(head, seeds) | np.isin(tail, seeds)
    neighbours = np.setdiff1d(np.r_[head[at_seed], tail[at_seed]], seeds)
    at_neighbour = (np.isin(head, neighbours) | np.isin(tail, neighbours)) & ~at_seed
    for mask, centres in ((at_seed, set(seeds.tolist())), (at_neighbour, set(neighbours.tolist()))):
        turn, queue = Counter(), []
        for e in rng.permutation(np.flatnonzero(mask)):
            outgoing = int(head[e]) in centres
            centre = int(head[e]) if outgoing else int(tail[e])
            group = (centre, int(graph.relation[e]), outgoing)
            # First by turn within the relation, then by turn within the entity.
            queue.append((turn[group], turn[centre, turn[group]], len(queue), e))
            turn[centre, turn[group]] += 1
            turn[group] += 1
        for *_, e in sorted(queue):
            if len(chosen) >= limit:
                break
            chosen.setdefault((graph.nodes[head[e]], graph.relations[graph.relation[e]], graph.nodes[tail[e]]))
    return list(chosen)


def draw_close_up(record: Record, limit: int = 100, seed: int = 0):
    """Node-link drawing in the KG-Adapter style: every edge drawn carries its relation label."""
    edges = close_up_edges(record, limit, seed)
    small = kg_data.Record("mintqa", str(record.id), record.question, record.seeds, record.answers, edges)
    gold = [t for t in record.gold if t in set(edges)]
    fig = kg_data.draw(small, kg_data.GoldPath("gold" if gold else "none", gold))
    at_seed = sum(h in record.seeds or t in record.seeds for h, _, t in edges)
    total = graph_stats(record)["seed_edges"]
    ax = fig.axes[0]
    for text in ax.texts:  # larger than in the KG-Adapter plots, where whole subgraphs had to fit
        if text.get_fontsize() < 8:
            text.set(fontsize=11, color="#111111" if text.get_fontsize() > 7 else "#2f6db5")
    for text, label in zip(ax.get_legend().get_texts(), ("seed entity", "answer", "intermediate gold entity",
                                                         "other entity", "gold edge")):
        text.set_text(label)
    ax.set_title(f"Close-up: {len(edges)} of {len(record.graph.head):,} edges "
                 f"({at_seed} of the {total:,} at the seed, {len(edges) - at_seed} further out)",
                 fontsize=14, loc="left")
    fig.edges = edges
    return fig


draw_whole, path_text = gtsqa_data.draw, gtsqa_data.path_text
