"""Run with: .venv/bin/python evolve-rep-app/data-inspection/test_gtsqa_data.py"""
from gtsqa_data import Graph, Record, graph_stats, ring_layout, seed_edges, split_label

A, B, C, D, X, Y = (f"{n} (Q{i})" for i, n in enumerate("ABCDXY", 1))
R, S = "r (P1)", "s (P2)"


def record(graph, gold, answers=("Q3",), seeds=(A,), hops=2):
    row = {"id": 1, "question": "q", "n_hops": hops, "seed_entities": list(seeds), "answer_node": C,
           "answer_subgraph": gold, "all_answers_wikikg2": list(answers), "graph_isomorphism": "(2)",
           "full_answer_subgraph_wikikg2": [[split_label(x)[0] for x in t] for t in gold]}
    return Record(row, Graph.from_triples(graph))


GOLD = [(A, R, B), (B, S, C)]
BASE = GOLD + [(D, R, A), (X, R, Y), (A, R, B)]  # last one is a duplicate


def test_counts_and_rings():
    rec = record(BASE, GOLD)
    stats = graph_stats(rec)
    assert (stats["entities"], stats["relations"], stats["edges"], stats["raw_edges"]) == (6, 2, 4, 5)
    assert (stats["ring_1"], stats["ring_2"], stats["unreachable"], stats["components"]) == (2, 1, 2, 2)
    assert (stats["gold_edges"], stats["gold_edges_in_graph"], stats["answers_in_graph"]) == (2, 2, 1)
    assert (stats["shorter_path"], stats["other_equal_path"]) == (0, 0)
    xy, band, _ = ring_layout(rec)
    assert len(xy) == 6 and band[rec.graph.index["Q3"]] == 2 and band[rec.graph.index["Q5"]] == 3


def test_other_paths():
    assert graph_stats(record(BASE + [(C, S, A)], GOLD))["shorter_path"] == 1
    assert graph_stats(record(BASE + [(D, S, C)], GOLD))["other_equal_path"] == 1
    assert graph_stats(record(BASE + [(A, S, B)], GOLD))["other_equal_path"] == 1  # parallel edge


def test_missing_gold():
    stats = graph_stats(record(BASE[:1], GOLD))
    assert (stats["gold_edges_in_graph"], stats["answers_in_graph"]) == (1, 0)


def test_labels():
    assert split_label("Mercury (planet) (Q308)") == ("Q308", "Mercury (planet)")
    same_label = Graph.from_triples([("John (Q1)", R, "John (Q2)")])
    assert len(same_label.nodes) == 2


def test_seed_edges():
    many = [(f"n{i} (Q{i})", R, A) for i in range(100, 400)]
    rec = record(many + [(A, S, C), (A, S, D), (X, S, A), (B, R, D)], [(A, S, C)], hops=1)
    groups = {(g["direction"], g["relation"]): g for g in seed_edges(rec, limit=20)}
    assert set(groups) == {("in", "P1"), ("out", "P2"), ("in", "P2")}  # rare relations survive, B-D is not at the seed
    assert sum(len(g["others"]) for g in groups.values()) == 20
    assert groups["in", "P1"]["total"] == 300
    assert groups["out", "P2"]["gold"] == {"Q3"} and groups["out", "P2"]["others"][0] == "Q3"
    assert sum(len(g["others"]) for g in seed_edges(rec, limit=1000)) == 303  # everything, when it fits


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
