"""Load, measure and draw GTSQA questions with their official question-specific graphs.

GTSQA (arXiv 2511.04473) ships real gold paths. Entities and relations are written "label (Q42)";
they are identified here by the id, because labels are not unique.
"""
from __future__ import annotations

import csv
import logging
import math
import re
import textwrap
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from matplotlib.collections import LineCollection
from matplotlib.font_manager import fontManager
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from kg_data import COLORS, OTHER_EDGE, PATH_EDGE

DATA_DIR = Path(__file__).resolve().parents[3] / "datasets" / "GTSQA"
GRAPH_FILE = DATA_DIR / "gtsqa-with-graphs" / "test-00000-of-00001.parquet"
STATS_FILE = DATA_DIR / "test_graph_stats.csv"
ENTITY = re.compile(r"^(.*) \(([QP]\d+)\)$", re.DOTALL)
# Fallbacks for Chinese, Japanese and Korean labels, where installed.
LABEL_FONTS = ["DejaVu Sans", *({"Arial Unicode MS", "Noto Sans CJK JP"} & {f.name for f in fontManager.ttflist})]
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # the fallbacks have no bold weight
MAX_RING = 4  # rings counted one by one; anything further is grouped


def split_label(text: str) -> tuple[str, str]:
    """"Paris (Q90)" -> ("Q90", "Paris")"""
    match = ENTITY.match(text)
    return (match[2], match[1]) if match else (text, text)


# ---------------------------------------------------------------- graphs

class Graph:
    """Unique triples of one graph, with nodes and relations as integer codes."""

    def __init__(self, flat: pa.Array):
        """`flat` is head, relation, tail, head, relation, tail, ..."""
        encoded = pc.dictionary_encode(flat)
        if isinstance(encoded, pa.ChunkedArray):
            encoded = encoded.combine_chunks()
        self.names: dict[str, str] = {}
        code_of: dict[str, int] = {}
        recode = []
        for text in encoded.dictionary.to_pylist():
            key, label = split_label(text)
            self.names.setdefault(key, label)
            recode.append(code_of.setdefault(key, len(code_of)))
        codes = np.asarray(recode)[encoded.indices.to_numpy(zero_copy_only=False)].reshape(-1, 3)
        self.raw_edges = len(codes)
        codes = np.unique(codes, axis=0)
        ids = list(code_of)
        node_codes, ends = np.unique(codes[:, [0, 2]], return_inverse=True)
        relation_codes, self.relation = np.unique(codes[:, 1], return_inverse=True)
        ends = ends.reshape(-1, 2)
        self.head, self.tail = ends[:, 0], ends[:, 1]
        self.nodes = [ids[c] for c in node_codes]
        self.relations = [ids[c] for c in relation_codes]
        self.index = {node: i for i, node in enumerate(self.nodes)}

    @classmethod
    def from_triples(cls, triples) -> "Graph":
        return cls(pa.array([part for triple in triples for part in triple], pa.string()))

    @cached_property
    def triples(self) -> set[tuple[str, str, str]]:
        return {(self.nodes[h], self.relations[r], self.nodes[t])
                for h, r, t in zip(self.head, self.relation, self.tail)}

    @cached_property
    def adjacency(self) -> csr_matrix:
        """Undirected; entries count parallel edges."""
        size, keep = len(self.nodes), self.head != self.tail
        h, t = self.head[keep], self.tail[keep]
        ones = np.ones(2 * len(h))
        return csr_matrix((ones, (np.r_[h, t], np.r_[t, h])), shape=(size, size))

    def search(self, starts: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Undirected hop distance from `starts` (-1 = unreachable) and number of shortest paths."""
        distance = np.full(len(self.nodes), -1)
        frontier = np.zeros(len(self.nodes))
        frontier[[self.index[s] for s in starts if s in self.index]] = 1
        paths, step = frontier.copy(), 0
        while frontier.any():
            distance[frontier > 0] = step
            frontier = self.adjacency @ frontier
            frontier[distance >= 0] = 0
            paths += frontier
            step += 1
        return distance, paths


# ---------------------------------------------------------------- records

@dataclass
class Record:
    row: dict
    graph: Graph

    def __post_init__(self):
        row = self.row
        self.id, self.question, self.n_hops = row["id"], row["question"], row["n_hops"]
        self.names = dict(self.graph.names)
        for text in [*row["seed_entities"], row["answer_node"], *(x for t in row["answer_subgraph"] for x in t)]:
            key, label = split_label(text)
            self.names.setdefault(key, label)
        self.seeds = [split_label(s)[0] for s in row["seed_entities"]]
        self.answer = split_label(row["answer_node"])[0]
        self.answers = list(dict.fromkeys([self.answer, *row["all_answers_wikikg2"]]))
        generated = [tuple(split_label(x)[0] for x in t) for t in row["answer_subgraph"]]
        # Every valid way to reach any valid answer, as the dataset card recommends for these graphs.
        self.gold = list(dict.fromkeys([*generated, *map(tuple, row["full_answer_subgraph_wikikg2"])]))

    def name(self, key: str) -> str:
        return self.names.get(key, key)


def load_questions(split: str) -> list[dict]:
    return pq.read_table(DATA_DIR / "gtsqa" / f"{split}.parquet").to_pylist()


def iter_records(ids: set[int] | None = None):
    """Stream test questions with their graphs; the file would need over 2 GB if read whole."""
    for batch in pq.ParquetFile(GRAPH_FILE).iter_batches(batch_size=16):
        graphs = batch.column("graph")
        rows = batch.drop_columns(["graph"]).to_pylist()
        for i, row in enumerate(rows):
            if ids is None or row["id"] in ids:
                yield Record(row, Graph(graphs[i].values.flatten()))


# ---------------------------------------------------------------- statistics

def graph_stats(record: Record) -> dict:
    graph, gold = record.graph, Graph.from_triples(record.gold)
    distance, _ = graph.search(record.seeds)
    degree = np.asarray(graph.adjacency.sum(axis=1)).ravel()

    def degrees(nodes):
        found = [degree[graph.index[n]] for n in nodes if n in graph.index]
        return float(np.mean(found)) if found else 0.0

    # Compare each seed's route to the answer in the full graph with its route in the gold subgraph.
    shorter = other_equal = False
    for seed in record.seeds:
        if seed not in graph.index or seed not in gold.index:
            continue
        (d_all, n_all), (d_gold, n_gold) = graph.search([seed]), gold.search([seed])
        if record.answer not in graph.index or record.answer not in gold.index:
            continue
        a, g = graph.index[record.answer], gold.index[record.answer]
        if d_gold[g] < 0:
            continue
        shorter |= bool(0 <= d_all[a] < d_gold[g])
        other_equal |= bool(d_all[a] == d_gold[g] and n_all[a] > n_gold[g])
    stats = {
        "id": record.id, "n_hops": record.n_hops, "entities": len(graph.nodes),
        "relations": len(graph.relations), "edges": len(graph.head), "raw_edges": graph.raw_edges,
        "self_loops": int((graph.head == graph.tail).sum()),
        "components": int(connected_components(graph.adjacency, directed=False)[0]),
        "unreachable": int((distance < 0).sum()),
        "max_degree": int(degree.max()), "seed_degree": degrees(record.seeds), "answer_degree": degrees(record.answers),
        "gold_edges": len(record.gold), "gold_edges_in_graph": len(set(record.gold) & graph.triples),
        "answers": len(record.answers), "answers_in_graph": sum(a in graph.index for a in record.answers),
        "seeds": len(record.seeds), "seeds_in_graph": sum(s in graph.index for s in record.seeds),
        "shorter_path": int(shorter), "other_equal_path": int(other_equal),
    }
    for ring in range(1, MAX_RING):
        stats[f"ring_{ring}"] = int((distance == ring).sum())
    stats[f"ring_{MAX_RING}plus"] = int((distance >= MAX_RING).sum())
    return stats


def load_graph_stats(hops=(1, 2), refresh: bool = False) -> list[dict]:
    """Statistics for every test question with these hop counts, cached as a CSV."""
    if refresh or not STATS_FILE.exists():
        wanted = {q["id"] for q in load_questions("test") if q["n_hops"] in hops}
        rows = [graph_stats(record) for record in iter_records(wanted)]
        with STATS_FILE.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, rows[0])
            writer.writeheader()
            writer.writerows(rows)
    with STATS_FILE.open() as handle:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]


def path_text(record: Record) -> str:
    return "\n".join(f"{record.name(h)}  --{record.name(r)}-->  {record.name(t)}" for h, r, t in record.gold)


# ---------------------------------------------------------------- drawing

def ring_layout(record: Record) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seeds in the middle, then one band per hop. Unreachable nodes go in the outermost band.

    Returns positions, the band of each node, and the outer radius of each band."""
    graph = record.graph
    distance, _ = graph.search(record.seeds)
    band = np.where(distance < 0, distance.max() + 1, distance)
    xy, angle = np.zeros((len(band), 2)), np.zeros(len(band))
    thickness = np.where(np.bincount(band) < 60, 0.45, 1.0)  # nearly empty bands stay thin
    thickness[0] = 1.0
    outer = np.cumsum(thickness)
    gold_nodes = list(dict.fromkeys(n for h, _, t in record.gold for n in (h, t)))
    fixed = [graph.index[n] for n in gold_nodes if n in graph.index and distance[graph.index[n]] != 0]
    fixed.sort(key=lambda i: band[i])
    for i, node in enumerate(fixed):
        angle[node] = 2 * math.pi * i / len(fixed) + 0.35
    seeds = np.flatnonzero(band == 0)
    for i, node in enumerate(seeds):
        angle[node] = 2 * math.pi * i / len(seeds) + math.pi / 2
        if len(seeds) > 1:
            xy[node] = 0.45 * math.cos(angle[node]), 0.45 * math.sin(angle[node])
    for ring in range(1, band.max() + 1):
        members = np.flatnonzero(band == ring)
        # Order by the angle of an inner neighbour, so that branches stay together, then space evenly.
        parent = np.array([
            next((angle[n] for n in graph.adjacency.indices[graph.adjacency.indptr[m]:graph.adjacency.indptr[m + 1]]
                  if band[n] == ring - 1), 0.0) for m in members])
        order = members[np.argsort(parent, kind="stable")]
        spread = 2 * math.pi * np.arange(len(order)) / max(1, len(order))
        depth = (np.arange(len(order)) * 0.618034) % 1  # even fill across the band
        free = ~np.isin(order, fixed)
        angle[order[free]] = spread[free]
        radius = outer[ring - 1] + thickness[ring] * np.where(free, 0.1 + 0.6 * depth, 0.4)
        xy[order] = np.c_[radius * np.cos(angle[order]), radius * np.sin(angle[order])]
    return xy, band, outer


def _kind(record: Record, node: str) -> str:
    return "answer" if node in record.answers else "topic" if node in record.seeds else "path"


def _label(ax, x, y, text, size, width=20, below=0):
    """`below` moves the label down by that many points."""
    ax.annotate(textwrap.fill(textwrap.shorten(text, 70, placeholder="…"), width), (x, y), (0, -below),
                textcoords="offset points", ha="center", va="top" if below else "center",
                fontsize=size, fontweight="bold", color="#111111", zorder=8,
                bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.75})


def draw_whole(record: Record, ax) -> dict:
    graph = record.graph
    xy, band, outer = ring_layout(record)
    segments = np.stack([xy[graph.head], xy[graph.tail]], axis=1)
    alpha = min(0.5, max(0.05, 900 / len(segments)))
    edges = LineCollection(segments, colors="#5d6671", linewidths=0.35, alpha=alpha, zorder=1)
    ax.add_collection(edges)
    points = ax.scatter(xy[:, 0], xy[:, 1], s=3, color="#7d8794", linewidths=0, zorder=2)

    shown = [t for t in record.gold if t in graph.triples]
    for head, _, tail in shown:
        ax.annotate("", xy[graph.index[tail]], xy[graph.index[head]], zorder=6,
                    arrowprops={"arrowstyle": "-|>", "color": PATH_EDGE, "lw": 2.6, "shrinkA": 8, "shrinkB": 9})
    gold_nodes = dict.fromkeys([*record.seeds, *(n for h, _, t in shown for n in (h, t)), *record.answers])
    for node in gold_nodes:
        if node in graph.index:
            x, y = xy[graph.index[node]]
            ax.scatter(x, y, s=230, color=COLORS[_kind(record, node)], edgecolors="#333333", linewidths=0.8, zorder=7)
            _label(ax, x, y - 0.2, record.name(node), 9)
    unreachable = int((graph.search(record.seeds)[0] < 0).sum())
    for ring in range(1, band.max() + 1):
        count = int((band == ring).sum())
        name = "not connected" if unreachable and ring == band.max() else f"{ring} hop{'s' * (ring > 1)}"
        ax.text(0, outer[ring] - 0.18, f"{name}: {count:,}", ha="center", va="center", fontsize=9, color="#30363d", zorder=5,
                bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": OTHER_EDGE, "lw": 0.6})
    ax.set_xlim(-outer[-1], outer[-1])
    ax.set_ylim(-outer[-1], outer[-1] + 0.1)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(f"Whole question graph: {len(graph.nodes):,} entities, {len(graph.relations):,} relations, "
                 f"{len(graph.head):,} edges", fontsize=12)
    return {"nodes": len(points.get_offsets()), "edges": len(edges.get_segments()), "gold": len(shown)}


def draw_gold(record: Record, ax):
    """Gold path alone: answers on the right, everything else placed by its distance to them."""
    gold = Graph.from_triples(record.gold)
    distance, _ = gold.search(record.answers)
    columns = defaultdict(list)
    for node, d in zip(gold.nodes, distance):
        columns[int(d)].append(node)
    position = {}
    for d, members in columns.items():
        members.sort(key=lambda n: (n not in record.seeds, n))
        for i, node in enumerate(members):
            position[node] = (-d, (len(members) - 1) / 2 - i + (0.12 * d if len(members) == 1 else 0))
    labels = defaultdict(list)
    for head, relation, tail in record.gold:
        labels[head, tail].append(record.name(relation))
    arrows = nx.DiGraph(list(labels))
    for bend in (0.0, 0.2):
        pairs = [p for p in labels if ((p[1], p[0]) in labels) == bool(bend)]
        if pairs:
            style = f"arc3,rad={bend}"
            nx.draw_networkx_edges(arrows, position, pairs, ax=ax, connectionstyle=style, edge_color=PATH_EDGE,
                                   width=2.4, arrowsize=18, node_size=900)
            nx.draw_networkx_edge_labels(
                arrows, position, {p: "\n".join(textwrap.fill(r, 24) for r in labels[p]) for p in pairs}, ax=ax,
                connectionstyle=style, label_pos=0.5 if len(labels) < 5 else 0.36, font_size=9, font_color=PATH_EDGE, rotate=False,
                bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.85})
    size = 10 if max(map(len, columns.values())) < 7 else 8
    for node, (x, y) in position.items():
        ax.scatter(x, y, s=700, color=COLORS[_kind(record, node)], edgecolors="#333333", linewidths=0.8, zorder=4)
        _label(ax, x, y, record.name(node), size, 24, below=16)
    xs, ys = zip(*position.values())
    ax.set_xlim(min(xs) - 0.4, max(xs) + 0.4)
    ax.set_ylim(min(ys) - 0.7, max(ys) + 0.7)
    ax.set_axis_off()
    ax.set_title(f"Gold path only ({len(record.gold)} edge{'s' * (len(record.gold) != 1)})", fontsize=12)


def draw(record: Record):
    fig, (left, right) = plt.subplots(1, 2, figsize=(21, 12), width_ratios=[1.35, 1])
    counts = draw_whole(record, left)
    draw_gold(record, right)
    missing = len(record.gold) - counts["gold"]
    lines = [record.question, "Answer: " + ", ".join(record.name(a) for a in record.answers)]
    lines.append(f"{record.n_hops}-hop, graph type {record.row['graph_isomorphism']}" +
                 (f"; {missing} gold edge(s) MISSING from the question graph" if missing else ""))
    fig.suptitle("\n".join(textwrap.fill(line, 150) for line in lines), fontsize=14, x=0.02, ha="left")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=11, mfc=COLORS[k], mec="#333333", label=l) for k, l in
               (("topic", "seed entity"), ("answer", "answer"), ("path", "intermediate gold entity"))]
    handles += [plt.Line2D([], [], color=PATH_EDGE, lw=3, label="gold edge"),
                plt.Line2D([], [], marker="o", ls="-", lw=0.6, ms=3, color="#7d8794", label="rest of the graph")]
    fig.legend(handles=handles, loc="lower center", ncols=5, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.counts = counts
    return fig


# ---------------------------------------------------------------- close-up of the seed edges

def seed_edges(record: Record, limit: int = 100, seed: int = 0) -> list[dict]:
    """About `limit` edges touching the seeds, grouped by seed, direction and relation.

    Every group keeps at least one edge and all its gold edges. The remaining places are dealt out
    one per group in turn, so frequent relations do not crowd out rare ones."""
    graph, gold, rng = record.graph, set(record.gold), np.random.default_rng(seed)
    groups = []
    for entity in dict.fromkeys(record.seeds):
        if entity not in graph.index:
            continue
        node = graph.index[entity]
        outgoing = graph.head == node
        for direction, mask, ends in (("in", (graph.tail == node) & ~outgoing, graph.head),
                                      ("out", outgoing, graph.tail)):
            for code in np.unique(graph.relation[mask]):
                relation = graph.relations[code]
                others = [graph.nodes[i] for i in rng.permutation(ends[mask & (graph.relation == code)])]
                is_gold = {o for o in others
                           if ((entity, relation, o) if direction == "out" else (o, relation, entity)) in gold}
                others.sort(key=lambda o: o not in is_gold)
                groups.append({"seed": entity, "direction": direction, "relation": relation, "others": others,
                               "gold": is_gold, "total": len(others), "keep": max(1, len(is_gold))})
    free = limit - sum(g["keep"] for g in groups)
    while free > 0 and any(g["keep"] < g["total"] for g in groups):
        for group in groups:
            if free > 0 and group["keep"] < group["total"]:
                group["keep"] += 1
                free -= 1
    for group in groups:
        group["others"] = group["others"][:group.pop("keep")]
    return sorted(groups, key=lambda g: (not g["gold"], -g["total"]))


def draw_seed_edges(record: Record, limit: int = 100, seed: int = 0):
    """Readable close-up: incoming relations left of each seed, outgoing ones right. Units are inches."""
    groups = seed_edges(record, limit, seed)
    row, gap, header = 0.19, 0.13, 0.75
    label_x, dot_x, half_width = 3.6, 5.3, 8.0
    sides = {}
    for entity in dict.fromkeys(g["seed"] for g in groups):
        for direction in ("in", "out"):
            sides[entity, direction] = [g for g in groups if (g["seed"], g["direction"]) == (entity, direction)]
    for group in groups:
        shown, total = len(group["others"]), group["total"]
        count = f" ({shown}\N{NO-BREAK SPACE}of\N{NO-BREAK SPACE}{total:,})" if shown < total else ""
        group["text"] = textwrap.fill(record.name(group["relation"]) + count, 27)
        group["span"] = max(shown * row, 0.18 * (1 + group["text"].count("\n")))
    size = lambda side: sum(g["span"] + gap for g in side)
    entities = [e for e in dict.fromkeys(record.seeds) if (e, "in") in sides]
    heights = {e: max(size(sides[e, "in"]), size(sides[e, "out"]), 1.0) + header for e in entities}
    top = 1.15
    total_height = top + sum(heights.values())
    fig = plt.figure(figsize=(2 * half_width, total_height))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(-half_width, half_width), ylim=(-total_height, 0))
    ax.set_axis_off()
    shorten = lambda text, width: text if len(text) <= width else text[:width - 1] + "…"

    def curve(x0, y0, x1, y1, color, width):
        s = np.linspace(0, 1, 30)
        ax.plot(x0 + (x1 - x0) * s, y0 + (y1 - y0) * (3 * s**2 - 2 * s**3), color=color, lw=width, zorder=1)

    y_top = -top
    for entity in entities:
        height = heights[entity]
        middle = y_top - header - (height - header) / 2
        ax.plot([-half_width + 0.2, half_width - 0.2], [y_top, y_top], color=OTHER_EDGE, lw=0.6)
        for direction, sign, word in (("in", -1, "Incoming"), ("out", 1, "Outgoing")):
            side = sides[entity, direction]
            shown, total = sum(len(g["others"]) for g in side), sum(g["total"] for g in side)
            ax.text(sign * label_x, y_top - 0.3, f"{word}: {len(side)} relation{'s' * (len(side) != 1)}, {shown:,} of {total:,} edges shown",
                    ha="center", va="center", fontsize=11, color="#30363d")
            y = middle + size(side) / 2
            for group in side:
                span = group["span"]
                centre = y - gap / 2 - span / 2
                color, width = (PATH_EDGE, 2.2) if group["gold"] else ("#8a939e", 0.9)
                curve(0, middle, sign * (label_x - 1.5), centre, color, width)
                ax.plot([sign * (label_x - 1.5), sign * (label_x + 1.2)], [centre, centre], color=color, lw=width, zorder=1)
                if direction == "in":  # the arrow always points from head to tail
                    ax.plot(sign * (label_x - 1.6), centre, marker=">", ms=6, color=color, zorder=3)
                ax.text(sign * label_x, centre, group["text"], ha="center", va="center", fontsize=10, fontweight="bold",
                        color=PATH_EDGE if group["gold"] else "#111111", zorder=4, parse_math=False,
                        bbox={"boxstyle": "round,pad=0.12", "fc": "white", "ec": "none"})
                for i, other in enumerate(group["others"]):
                    level, gold = centre + ((len(group["others"]) - 1) / 2 - i) * row, other in group["gold"]
                    curve(sign * (label_x + 1.2), centre, sign * dot_x, level, *((PATH_EDGE, 2.2) if gold else ("#8a939e", 0.7)))
                    kind = _kind(record, other)
                    ax.plot(sign * dot_x, level, marker=">" if direction == "out" else "o", ms=7 if kind != "path" else 5,
                            mfc=COLORS[kind] if kind != "path" else "#7d8794", mec="#333333", mew=0.4, zorder=3)
                    ax.text(sign * (dot_x + 0.12), level, shorten(record.name(other), 32), va="center",
                            ha="left" if sign > 0 else "right", fontsize=9, fontweight="bold" if gold else "normal",
                            color="#111111", parse_math=False, family=LABEL_FONTS)
                y -= span + gap
        ax.text(0, middle, textwrap.fill(record.name(entity), 18), ha="center", va="center", fontsize=11, fontweight="bold",
                parse_math=False, family=LABEL_FONTS, zorder=5, bbox={"boxstyle": "round,pad=0.4", "fc": COLORS["topic"], "ec": "#333333", "lw": 0.8})
        y_top -= height
    shown, total = sum(len(g["others"]) for g in groups), sum(g["total"] for g in groups)
    ax.text(-half_width + 0.2, -0.3, f"Edges at the seed entities: {shown:,} of {total:,} shown", fontsize=14, va="center")
    handles = [plt.Line2D([], [], marker="s", ls="", ms=10, mfc=COLORS["topic"], mec="#333333", label="seed entity"),
               plt.Line2D([], [], marker="o", ls="", ms=8, mfc=COLORS["answer"], mec="#333333", label="answer"),
               plt.Line2D([], [], color=PATH_EDGE, lw=2.5, label="gold edge"),
               plt.Line2D([], [], color="#8a939e", lw=1, label="other edge")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(-half_width + 0.1, -0.75), bbox_transform=ax.transData,
              ncols=4, fontsize=10, frameon=False)
    return fig
