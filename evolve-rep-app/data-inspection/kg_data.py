"""Load, inspect and draw the WebQSP / CWQ examples in KG-Adapter-Training-Data.

The files hold a question, answers and a KG subgraph, but no gold path. Paths are recovered here:
  gold      WebQSP logical form executed on the subgraph, reaching an annotated answer
  inferred  shortest path from a topic entity to an answer (a guess, not an annotation)
  none      no path could be recovered; `reason` says why
"""
from __future__ import annotations

import json
import math
import random
import re
import textwrap
import zipfile
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx

DATA_DIR = Path(__file__).resolve().parents[3] / "datasets" / "KG-Adapter-Training-Data"
FILE_PREFIX = {"webqsp": "webqsp", "cwq": "compwebq", "grailqa": "grailqa"}
MID = re.compile(r"^[mg]\.[0-9a-z_]+$")
# Paths through shared types ("both are a Person") say nothing about the question.
TYPE_RELATIONS = {"type.object.type", "common.topic.notable_types", "common.topic.notable_for"}

Triple = tuple[str, str, str]


@dataclass
class Record:
    dataset: str
    id: str
    question: str
    topics: list[str]
    answers: list[str]  # node ids in WebQSP, names in CWQ
    triples: list[Triple]
    logical_form: str | None = None
    names: dict[str, str] = field(default_factory=dict, repr=False)

    @property
    def nodes(self) -> list[str]:
        return list(dict.fromkeys(n for h, _, t in self.triples for n in (h, t)))

    def name(self, node: str) -> str:
        return self.names.get(node, node).strip('"')


@dataclass
class GoldPath:
    status: str
    edges: list[Triple]
    reason: str = ""


# ---------------------------------------------------------------- loading

def load_raw(dataset: str, split: str, data_dir: Path = DATA_DIR) -> list[dict]:
    member = f"end2end_data/{FILE_PREFIX[dataset]}_{split}.json"
    for path in sorted(Path(data_dir).glob("*.zip")):
        with zipfile.ZipFile(path) as archive:
            if member in archive.namelist():
                with archive.open(member) as handle:
                    return json.load(handle)
    raise FileNotFoundError(f"{member} is not in any zip under {data_dir}")


def load_names(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Freebase id -> name, from every local file that pairs the two."""
    names: dict[str, str] = {}
    for split in ("train", "eval", "test"):
        for row in load_raw("webqsp", split, data_dir):
            for name, mid in row["entities"]:
                names.setdefault(mid, name)
            for mid, name in row["answers"]:
                if name:
                    names.setdefault(mid.removeprefix("ns:"), name)
    for split in ("train", "eval", "test"):
        for row in load_raw("grailqa", split, data_dir):
            query, answer = row["graph_query"], row["answer"]
            if isinstance(query, dict):
                nodes = query["nodes"]
                for mid, kind, name in zip(nodes["id"], nodes["node_type"], nodes["friendly_name"]):
                    if kind == "entity" and name:
                        names.setdefault(mid, name)
            if isinstance(answer, dict):
                for mid, name in zip(answer["answer_argument"], answer.get("entity_name", [])):
                    if name:
                        names.setdefault(mid, name)
    return names


def guess_topics(question: str, nodes: list[str], answers: list[str]) -> list[str]:
    """Nodes named in the question; longest match wins ("New York City" over "New York")."""
    text, found = question.casefold(), []
    for node in sorted(nodes, key=len, reverse=True):
        name = node.casefold()
        if len(name) < 3 or node in answers or MID.match(node):
            continue
        match = re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text)
        if match:
            found.append(node)
            text = text[: match.start()] + "\0" * len(name) + text[match.end():]
    return found


def to_record(dataset: str, row: dict, names: dict[str, str] | None = None) -> Record:
    triples = [tuple(t) for t in row["kg_tuples"]]
    if dataset == "webqsp":
        form = row["s_expression"]
        return Record(
            dataset, row["id"], row["question"],
            topics=[mid for _, mid in row["entities"]],
            answers=[mid.removeprefix("ns:") for mid, _ in row["answers"]],
            triples=triples,
            logical_form=form if form and form != "null" else None,
            names=names or {},
        )
    record = Record(dataset, row["id"], row["question"], [], list(row["answers"]), triples)
    record.topics = guess_topics(record.question, record.nodes, record.answers)
    return record


def sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    return random.Random(seed).sample(rows, n)


# ---------------------------------------------------------------- path recovery

class CannotExecute(Exception):
    pass


def parse(form: str):
    tokens = re.findall(r'\(|\)|"[^"]*"[^\s()]*|[^\s()]+', form)

    def read():
        token = tokens.pop(0)
        if token != "(":
            return token
        items = []
        while tokens[0] != ")":
            items.append(read())
        tokens.pop(0)
        return items

    return read()


def literal(value: str) -> str:
    return value.split("^^")[0].strip('"')


def sort_key(value: str):
    text = literal(value)
    try:
        return (1, float(text), "")
    except ValueError:
        date = re.match(r"(-?\d{4})-(.*)", text)  # keep "1999-05-01" comparable with "1999"
        return (1, float(date[1]), date[2]) if date else (0, 0.0, text)


def execute(form: str, triples: list[Triple]) -> dict[str, tuple[Triple, ...]]:
    """Run a logical form. Returns each result node with the triples that support it."""
    by_head, by_tail, literals = defaultdict(list), defaultdict(list), defaultdict(list)
    for triple in dict.fromkeys(triples):
        head, relation, tail = triple
        by_head[head, relation].append(triple)
        by_tail[tail, relation].append(triple)
        if not MID.match(tail) and tail not in literals[literal(tail)]:
            literals[literal(tail)].append(tail)

    def merge(*supports):
        return tuple(dict.fromkeys(t for support in supports for t in support))

    def join(relation, values):
        result = {}
        for node, support in values.items():
            if isinstance(relation, list):  # (R relation): follow the edge head -> tail
                for triple in by_head[node, relation[1]]:
                    result.setdefault(triple[2], merge(support, [triple]))
            else:
                for triple in by_tail[node, relation]:
                    result.setdefault(triple[0], merge(support, [triple]))
        return result

    def run(expr):
        if isinstance(expr, str):
            if MID.match(expr):
                return {expr: ()}
            if "^^" in expr or expr.startswith('"'):
                return {node: () for node in literals[literal(expr)]}
            return join("type.object.type", {node: () for node in literals[expr]})
        op = expr[0]
        if op == "JOIN":
            return join(expr[1], run(expr[2]))
        if op == "AND":
            left, right = run(expr[1]), run(expr[2])
            return {n: merge(left[n], right[n]) for n in left if n in right}
        if op in ("ARGMAX", "ARGMIN"):
            relation, scored = expr[2], []
            for node, support in run(expr[1]).items():
                if isinstance(relation, list) and relation[0] != "R":
                    raise CannotExecute("nested ARGMAX/ARGMIN relation")
                edges = by_tail[node, relation[1]] if isinstance(relation, list) else by_head[node, relation]
                for edge in edges:
                    value = edge[0] if isinstance(relation, list) else edge[2]
                    scored.append((sort_key(value), node, merge(support, [edge])))
            if not scored:
                return {}
            best = (max if op == "ARGMAX" else min)(s[0] for s in scored)
            return {node: support for key, node, support in scored if key == best}
        raise CannotExecute(f"unsupported operator {op}")

    return run(parse(form))


def shortest_paths(record: Record) -> list[Triple]:
    """For each topic the nearest answer, and for each answer the nearest topic."""
    neighbours = defaultdict(list)
    for triple in record.triples:
        if triple[1] not in TYPE_RELATIONS and triple[0] != triple[2]:
            neighbours[triple[0]].append((triple[2], triple))
            neighbours[triple[2]].append((triple[0], triple))

    def search(start, targets):
        previous, queue = {start: None}, deque([start])
        while queue:
            node = queue.popleft()
            if node in targets:
                path = []
                while previous[node]:
                    node, triple = previous[node]
                    path.append(triple)
                return path[::-1]
            for other, triple in neighbours[node]:
                if other not in previous:
                    previous[other] = (node, triple)
                    queue.append(other)
        return []

    topics = set(record.topics) - set(record.answers)
    answers = set(record.answers)
    edges = [t for topic in record.topics if topic in topics for t in search(topic, answers)]
    edges += [t for answer in record.answers for t in search(answer, topics)]
    return list(dict.fromkeys(edges))


def find_path(record: Record) -> GoldPath:
    nodes, why = set(record.nodes), "dataset has no logical form"
    present = [a for a in record.answers if a in nodes]
    if record.dataset == "webqsp":
        why = "no logical form in this record"
        if record.logical_form:
            try:
                result = execute(record.logical_form, record.triples)
                edges = list(dict.fromkeys(t for a in present for t in result.get(a, ())))
                if edges:
                    return GoldPath("gold", edges)
                why = ("logical form reaches a node that is not an annotated answer" if result
                       else "subgraph lacks an edge the logical form needs")
            except CannotExecute as error:
                why = str(error)
    if not present:
        return GoldPath("none", [], f"{why}; answer is not in the subgraph")
    if not nodes & set(record.topics):
        return GoldPath("none", [], f"{why}; no topic entity found in the subgraph")
    edges = shortest_paths(record)
    if edges:
        return GoldPath("inferred", edges, why)
    return GoldPath("none", [], f"{why}; topic and answer are not connected")


def path_hops(record: Record, path: GoldPath) -> int | None:
    """Longest topic-to-answer distance along the path edges."""
    graph = nx.Graph((h, t) for h, _, t in path.edges)
    distances = [
        min(nx.shortest_path_length(graph, topic, a) for topic in record.topics
            if topic in graph and nx.has_path(graph, topic, a))
        for a in record.answers
        if a in graph and any(t in graph and nx.has_path(graph, t, a) for t in record.topics)
    ]
    return max(distances) if distances else None


def path_text(record: Record, path: GoldPath) -> str:
    return "\n".join(f"{record.name(h)}  --{r}-->  {record.name(t)}" for h, r, t in path.edges)


# ---------------------------------------------------------------- drawing

COLORS = {"topic": "#f2a93b", "answer": "#4caf72", "path": "#6fa8dc", "other": "#dde1e6"}
PATH_EDGE, OTHER_EDGE = "#c0392b", "#b4bac2"


def short_relation(relation: str) -> str:
    """film.actor.film..film.performance.film -> film..film"""
    return "..".join(part.split(".")[-1] for part in relation.split(".."))


def build_graph(record: Record) -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.add_nodes_from(record.nodes)
    for head, relation, tail in dict.fromkeys(record.triples):
        graph.add_edge(head, tail, key=relation)
    return graph


def layout(graph: nx.MultiDiGraph, path_nodes: set[str] = frozenset()) -> dict[str, tuple[float, float]]:
    """Lay out each component alone, fan leaves around their hub, then pack in rows."""
    simple = nx.Graph((u, v) for u, v in graph.edges() if u != v)
    simple.add_nodes_from(graph)
    blocks = []
    for component in sorted(nx.connected_components(simple), key=lambda c: (-len(c), min(c))):
        part = simple.subgraph(sorted(component))
        leaves = defaultdict(list)
        if len(part) > 2:
            for node in sorted(part):
                if part.degree(node) == 1:
                    leaves[next(iter(part[node]))].append(node)
        core = part.subgraph(sorted(set(part) - {l for group in leaves.values() for l in group}))
        radius = {hub: 1.0 + 0.055 * len(group) for hub, group in leaves.items()}
        local = {next(iter(core)): (0.0, 0.0)}
        if len(core) > 1:
            weighted = nx.Graph()
            for u, v in core.edges():
                weighted.add_edge(u, v, length=1.3 + 0.8 * (radius.get(u, 0) + radius.get(v, 0)))
            local = _kamada_kawai(weighted)
        for hub, group in leaves.items():
            x, y = local[hub]
            blocked = sorted(math.atan2(local[n][1] - y, local[n][0] - x) for n in core[hub])
            for i, (leaf, angle) in enumerate(zip(group, _free_angles(blocked, len(group)))):
                reach = radius[hub] * (1.0 if len(group) < 9 else (0.72, 1.0, 1.28)[i % 3])
                if leaf in path_nodes:  # outer ring, leaving room for the relation label
                    reach = 1.6 * max(1.2, radius[hub])
                local[leaf] = (x + reach * math.cos(angle), y + reach * math.sin(angle))
        if len(part) == 2:
            local = {node: (1.3 * i, 0.0) for i, node in enumerate(local)}
        left, bottom = (min(p[axis] for p in local.values()) for axis in (0, 1))
        size = [max(p[axis] for p in local.values()) - low for axis, low in ((0, left), (1, bottom))]
        blocks.append(({n: (x - left, y - bottom) for n, (x, y) in local.items()}, *size))

    pad_x, pad_y = 0.9, 0.45
    area = sum((w + pad_x) * (h + pad_y) for _, w, h in blocks)
    row_width = max(max(w for _, w, _ in blocks), math.sqrt(1.6 * area), 4.0)
    positions, x0, y0, row_height = {}, 0.0, 0.0, 0.0
    for local, w, h in sorted(blocks, key=lambda b: (path_nodes.isdisjoint(b[0]), -b[2])):
        if x0 and x0 + w > row_width:
            x0, y0, row_height = 0.0, y0 - row_height - pad_y, 0.0
        row_height = max(row_height, h)
        for node, (x, y) in local.items():
            positions[node] = (x0 + x, y0 - h + y)
        x0 += w + pad_x
    return positions


def _kamada_kawai(graph: nx.Graph) -> dict[str, tuple[float, float]]:
    """Kamada-Kawai, rescaled so that edges have their requested length on average."""
    raw = nx.kamada_kawai_layout(graph, weight="length")
    drawn = sum(math.dist(raw[u], raw[v]) for u, v in graph.edges())
    wanted = sum(length for _, _, length in graph.edges(data="length"))
    return {n: (float(x) * wanted / drawn, float(y) * wanted / drawn) for n, (x, y) in raw.items()}


def _free_angles(blocked: list[float], count: int) -> list[float]:
    """Spread `count` angles over the gaps between edges already leaving a hub."""
    if not blocked:
        return [2 * math.pi * i / count for i in range(count)]
    gaps = [(a, (b - a) if b > a else (b - a + 2 * math.pi))
            for a, b in zip(blocked, blocked[1:] + [blocked[0] + 2 * math.pi])]
    shares = [0] * len(gaps)
    for _ in range(count):  # give each leaf to the gap that stays widest per leaf
        best = max(range(len(gaps)), key=lambda i: gaps[i][1] / (shares[i] + 2))
        shares[best] += 1
    return [start + width * (i + 1) / (share + 1)
            for (start, width), share in zip(gaps, shares) for i in range(share)]


def draw(record: Record, path: GoldPath | None = None):
    """Draw every node and triple of the subgraph, with the recovered path highlighted."""
    path = path or find_path(record)
    graph, on_path = build_graph(record), set(path.edges)
    if not graph:
        fig, ax = plt.subplots(figsize=(8, 2))
        ax.set_axis_off()
        ax.text(0.5, 0.5, f"{record.question}\n(empty subgraph)", ha="center")
        return fig
    path_nodes = {n for h, _, t in path.edges for n in (h, t)}
    positions = layout(graph, path_nodes)
    xs, ys = zip(*positions.values())
    span_x, span_y = max(xs) - min(xs) + 1.2, max(ys) - min(ys) + 0.8
    inches = min(2.4, 26 / span_x, 24 / span_y)  # per layout unit
    width, height = max(12, inches * span_x), max(4, inches * span_y + 1.5)
    fig, ax = plt.subplots(figsize=(width, height))

    groups = {"topic": [], "answer": [], "path": [], "other": []}
    for node in graph:
        kind = ("answer" if node in record.answers else "topic" if node in record.topics
                else "path" if node in path_nodes else "other")
        groups[kind].append(node)
    sizes = {"topic": 1100, "answer": 800, "path": 600, "other": 130}
    for kind, nodes in groups.items():
        nx.draw_networkx_nodes(graph, positions, nodes, node_color=COLORS[kind], node_size=sizes[kind],
                               edgecolors="#555555", linewidths=0.6, ax=ax)

    # One arrow per ordered node pair; its label lists every relation between the two.
    for highlighted in (False, True):
        labels = defaultdict(list)
        for head, tail, relation in graph.edges(keys=True):
            if ((head, relation, tail) in on_path) == highlighted:
                labels[head, tail].append(short_relation(relation))
        if not labels:
            continue
        arrows = nx.DiGraph(list(labels))
        arrows.add_nodes_from(graph)
        # Curve pairs that are linked both ways, and context running beside a path edge.
        def curved(pair):
            return graph.has_edge(pair[1], pair[0]) or (not highlighted and any(
                (pair[0], r, pair[1]) in on_path for r in graph[pair[0]][pair[1]]))
        for bend in (0.0, 0.18):
            pairs = [p for p in labels if curved(p) == bool(bend)]
            if not pairs:
                continue
            style = f"arc3,rad={bend if highlighted else -bend}"
            nx.draw_networkx_edges(
                arrows, positions, pairs, ax=ax, connectionstyle=style, arrowsize=18 if highlighted else 9,
                width=3.0 if highlighted else 0.8, edge_color=PATH_EDGE if highlighted else OTHER_EDGE,
                node_size=[1100 if n in path_nodes or n in record.topics else 130 for n in arrows],
                nodelist=list(arrows))
            nx.draw_networkx_edge_labels(
                arrows, positions, {p: "\n".join(labels[p]) for p in pairs}, ax=ax, connectionstyle=style,
                font_size=10 if highlighted else 6.5, font_color=PATH_EDGE if highlighted else "#7a828c",
                font_weight="bold" if highlighted else "normal",
                bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.8})

    for node, (x, y) in positions.items():
        major = node in path_nodes or node in record.topics or node in record.answers
        label = textwrap.fill(textwrap.shorten(record.name(node), 60, placeholder="…"), 22)
        ax.text(x, y, label, ha="center", va="center", fontsize=11 if major else 7.5,
                fontweight="bold" if major else "normal", color="#111111" if major else "#444a52", zorder=5)

    answers = ", ".join(record.name(a) for a in record.answers[:6]) or "(none)"
    if len(record.answers) > 6:
        answers += f" … ({len(record.answers)} total)"
    status = {"gold": "GOLD path (from logical form)", "inferred": "INFERRED path (shortest path, not gold)",
              "none": "NO path"}[path.status]
    title = f"{record.question}\nAnswer: {answers}\n{status}" + (f": {path.reason}" if path.reason else "")
    ax.set_title("\n".join(textwrap.fill(line, 120) for line in title.split("\n")), fontsize=14, loc="left")
    handles = [plt.Line2D([], [], marker="o", ls="", ms=11, mfc=COLORS[k], mec="#555555", label=l) for k, l in
               (("topic", "topic entity"), ("answer", "answer"), ("path", "on path"), ("other", "other"))]
    handles.append(plt.Line2D([], [], color=PATH_EDGE, lw=3, label="path edge"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncols=5, fontsize=10)
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.set_ylim(min(ys) - 0.4, max(ys) + 0.4)
    ax.set_aspect("equal")
    ax.set_axis_off()
    fig.tight_layout()
    return fig


def summary_row(record: Record, path: GoldPath) -> dict:
    return {"dataset": record.dataset, "question": record.question, "path": path.status,
            "hops": path_hops(record, path), "nodes": len(record.nodes), "edges": len(set(record.triples)),
            "components": nx.number_connected_components(nx.Graph(build_graph(record))),
            "answer in subgraph": bool(set(record.answers) & set(record.nodes)), "reason": path.reason}
