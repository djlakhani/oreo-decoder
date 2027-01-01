"""Run with: .venv/bin/python evolve-rep-app/data-inspection/test_mintqa_data.py"""
from gtsqa_data import Graph
from mintqa_data import close_up_edges, graph_stats, mode, to_record

GOLD = [["S", "author", "M"], ["M", "educated at", "A"]]


def record(triples, gold=GOLD):
    question = {"number": 7, "question": "q", "num_hops": len(gold), "triple": gold, "type": ["N"] * len(gold)}
    return to_record(question, ["S"], ["A"], Graph.from_triples(triples), "test")


def test_stats():
    s = graph_stats(record(GOLD + [["S", "country", "C"], ["X", "cites", "S"], ["S", "same as", "S"], ["Y", "author", "Z"]]))
    assert (s["entities"], s["unique_entities"], s["relations"], s["unique_relations"]) == (12, 7, 6, 5)
    assert (s["seed_edges"], s["seed_edges_in"], s["seed_edges_out"], s["seed_unique_relations"]) == (4, 2, 3, 4)
    assert (s["within_1_hop"], s["within_2_hops"], s["unreachable"], s["self_loops"]) == (3, 4, 2, 1)
    assert (s["gold_edges_in_graph"], s["answer_in_graph"]) == (2, 1)


def test_missing_gold():
    s = graph_stats(record(GOLD[:1]))
    assert (s["gold_edges_in_graph"], s["answer_in_graph"]) == (1, 0)


def test_mode():
    assert mode([3, 1, 3, 2]) == (3, 2, 1)
    assert mode([5, 4, 4, 5]) == (4, 2, 2)


def test_close_up():
    seed_edges = [["S", "country", "C"], ["X", "cites", "S"]]
    hub = [["C", "member of", f"o{i}"] for i in range(300)] + [["C", "capital", "K"]]
    far = [["K", "twinned with", "Q"]]
    edges = close_up_edges(record(GOLD + seed_edges + hub + far), limit=20)
    assert len(edges) == len(set(edges)) == 20
    assert {tuple(t) for t in GOLD + seed_edges} <= set(edges)
    assert ("C", "capital", "K") in edges  # rare relation survives next to 300 "member of" edges
    assert ("K", "twinned with", "Q") not in edges  # two hops from the seed
    many = close_up_edges(record(GOLD + [[f"p{i}", "cites", "S"] for i in range(300)] + hub), limit=100)
    assert len(many) == 100 and sum("S" in (h, t) for h, _, t in many) == 99  # the seed's own edges come first


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
