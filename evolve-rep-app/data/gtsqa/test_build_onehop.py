"""Run with: .venv/bin/python evolve-rep-app/data/gtsqa/test_build_onehop.py"""
import pyarrow as pa

from build_onehop import clean_question, merge_labels, parse_seed, pick_validation

A, B, C, D = (f"{n} (Q{i})" for i, n in enumerate("ABCD", 1))
R, S = "r (P1)", "s (P2)"


def clean(graph, seeds=(A,), answers=("Q2",), gold=(("Q1", "P1", "Q2"),)):
    row = {"id": 1, "question": "q", "paraphrased_question": None, "seed_entities": list(seeds), "answer_node": B,
           "answer_subgraph": [[A, R, B]], "all_answers_wikikg2": list(answers), "sparql_query": "",
           "full_answer_subgraph_wikikg2": [list(t) for t in gold], "graph_isomorphism": "(1)", "redundant": False,
           "test_type": []}
    question, graph, labels = clean_question(row, pa.array([x for t in graph for x in t], pa.string()))
    return question, graph.triples, labels


def test_direction_and_duplicates():
    question, triples, _ = clean([(A, R, B), (A, R, B), (C, S, A), (B, S, C), (A, S, A)])
    assert triples == {("Q1", "P1", "Q2"), ("Q3", "P2", "Q1"), ("Q1", "P2", "Q1")}  # B-C touches no seed
    assert question["n_edges"] == 3 and not question["flag_missing_gold"]


def test_same_label_different_entity():
    _, triples, labels = clean([(A, R, "John (Q8)"), (A, R, "John (Q9)")])
    assert len(triples) == 2 and labels["Q8"] == labels["Q9"] == "John"


def test_id_is_matched_whole():
    _, triples, _ = clean([(A, R, B), ("A (Q11)", R, C), ("x (Q1) y (Q5)", R, C)])
    assert triples == {("Q1", "P1", "Q2")}


def test_multiple_seeds():
    _, triples, _ = clean([(B, R, A), (B, S, C), (B, S, D)], seeds=(A, C))
    assert triples == {("Q2", "P1", "Q1"), ("Q2", "P2", "Q3")}


def test_problems_are_flagged():
    question, _, labels = clean([(A, S, C), (C, S, "Late (Q7)")], answers=("Q2", "Q7", "Q99", "Q2"))
    assert question["flag_missing_gold"] and question["flag_missing_answer"] and not question["flag_missing_seed"]
    assert question["answer_ids"] == ["Q2", "Q7", "Q99"] and question["answer_labels"] == ["B", "Late", "Q99"]
    question, _, _ = clean([(C, S, D)])
    assert question["flag_empty_graph"] and question["flag_missing_seed"]


def test_labels_and_seeds():
    _, _, labels = clean([(A, R, "St.\u00a0Louis  City (Q2)")])
    assert labels["Q2"] == "St. Louis City"
    assert parse_seed("Louis Castex (Q3261445), French") == ("Q3261445", "Louis Castex", True)
    assert parse_seed("Mercury (planet) (Q308)") == ("Q308", "Mercury (planet)", False)


def test_real_label_beats_id():
    assert merge_labels([{"Q1": "Q1", "Q2": "B"}, {"Q1": "A", "Q2": "other"}, {"Q3": "Q3"}]) == {"Q1": "A", "Q2": "B", "Q3": "Q3"}


def test_validation_shares_no_answers():
    answers = {i: [f"Q{i // 2}"] + ([f"Q{i // 2 + 1}"] if i % 7 == 0 else []) for i in range(400)}
    answers.update({i: ["Q9999"] for i in range(400, 450)})  # too large a group
    chosen = pick_validation(answers, size=60)
    inside = {a for i in chosen for a in answers[i]}
    outside = {a for i in answers if i not in chosen for a in answers[i]}
    assert len(chosen) == 60 and not inside & outside and "Q9999" not in inside
    assert chosen == pick_validation(answers, size=60)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
