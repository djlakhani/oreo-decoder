"""Run with: .venv/bin/python evolve-rep-app/test_kg_data.py"""
from kg_data import Record, execute, find_path, guess_topics

T = [
    ("m.a", "p.p.child", "m.b"), ("m.a", "p.p.child", "m.c"),
    ("m.b", "p.p.gender", "m.f"), ("m.c", "p.p.gender", "m.g"),
    ("m.b", "p.p.born", '"1999"'), ("m.c", "p.p.born", '"2003-05-01"'),
]


def test_execute():
    assert execute("(JOIN p.p.child m.b)", T) == {"m.a": (T[0],)}
    assert set(execute("(JOIN (R p.p.child) m.a)", T)) == {"m.b", "m.c"}
    both = "(AND (JOIN p.p.gender m.f) (JOIN (R p.p.child) m.a))"
    assert execute(both, T) == {"m.b": (T[2], T[0])}
    assert execute("(ARGMAX (JOIN (R p.p.child) m.a) p.p.born)", T) == {"m.c": (T[1], T[5])}
    assert execute("(ARGMIN (JOIN (R p.p.child) m.a) p.p.born)", T) == {"m.b": (T[0], T[4])}


def test_find_path():
    def path(form, answers, dataset="webqsp"):
        return find_path(Record(dataset, "x", "q", ["m.a"], answers, T, form))
    assert path("(JOIN (R p.p.child) m.a)", ["m.b"]).edges == [T[0]]
    assert path("(JOIN (R p.p.child) m.a)", ["m.b"]).status == "gold"
    fallback = path("(JOIN (R p.p.missing) m.a)", ["m.f"])
    assert (fallback.status, fallback.edges) == ("inferred", [T[0], T[2]])
    assert path(None, ["m.zzz"]).status == "none"
    assert path("(JOIN (R p.p.child) m.a)", ["m.b"], "cwq").status == "inferred"


def test_topics():
    assert guess_topics("Who runs New York City?", ["New York", "New York City"], []) == ["New York City"]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
