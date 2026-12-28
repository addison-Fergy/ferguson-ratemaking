import pytest

pytest.importorskip("pandas")

import numpy as np
import pandas as pd

from ferguson_ratemaking.audit import Selection
from ferguson_ratemaking.run.choices import Pick, decide
from ferguson_ratemaking.run.graph import Cache, Graph, Step, StepFailed, content_hash, evaluate


def graph(calls):
    def step(name, needs, f):
        def compute(g):
            calls.append(name)
            return f(g)
        return Step(name, compute, needs)
    return Graph([step("total", ("half", "b"), lambda g: g["half"] + g["b"]), step("half", ("a",), lambda g: g["a"] // 2),
                  step("other", ("b",), lambda g: -g["b"])])


def test_only_what_changed_is_recomputed():
    calls, cache = [], Cache()
    g = graph(calls)
    assert evaluate(g, ["total", "other"], {"a": 4, "b": 1}, cache)[0]["total"] == 3
    assert calls == ["half", "total", "other"]
    calls.clear()
    evaluate(g, ["total", "other"], {"a": 4, "b": 2}, cache)
    assert calls == ["total", "other"]
    calls.clear()
    # a changes but its half does not, so nothing after it moves
    _, _, log = evaluate(g, ["total"], {"a": 5, "b": 2}, cache)
    assert calls == ["half"] and [e.action for e in log] == ["computed", "reused"]
    assert g.downstream(["a"]) == ["total", "half"] and g.downstream(["b"]) == ["total", "other"]


def test_a_step_sees_only_what_it_declares():
    g = Graph([Step("x", lambda g: g["b"], ("a",), "Sneaky step")])
    with pytest.raises(StepFailed, match="Sneaky step: 'b'"):
        evaluate(g, ["x"], {"a": 1, "b": 2}, Cache())


def test_broken_graphs_say_where():
    loop = Graph([Step("a", lambda g: 1, ("b",)), Step("b", lambda g: 1, ("a",))])
    with pytest.raises(ValueError, match="depends on itself"):
        evaluate(loop, ["a"], {}, Cache())
    with pytest.raises(KeyError, match="'a' needs 'z'"):
        evaluate(Graph([Step("a", lambda g: 1, ("z",))]), ["a"], {}, Cache())
    with pytest.raises(ValueError, match="two steps"):
        Graph([Step("a", lambda g: 1, ())] * 2)


def test_content_hashes():
    f = pd.DataFrame({"d": pd.to_datetime(["2024-01-01", None]), "t": ["x", None], "n": [1.5, np.nan]})
    assert content_hash(f) == content_hash(f.copy())
    seen = [f, f.assign(n=[1.5, 2.0]), f.assign(t=["x", "None"]), f.rename(columns={"n": "m"}), f[::-1], f[:1],
            1, "1", 1.5, None, True, (1, 2), ((1,), 2), {"a": 1}, {"a": 2}, Selection("a", 1.0), Selection("a", 2.0), np.array([1, 2]), np.array([1.0, 2.0])]
    assert len({content_hash(x) for x in seen}) == len(seen)
    assert content_hash(1) == content_hash(1.0)
    with pytest.raises(TypeError):
        content_hash(object())


def test_choices():
    options = {"all": 1.1, "last 3": 1.2}
    assert decide(Pick("last 3"), options).value == 1.2
    assert (decide(1.15, options).value, decide(1.15, options).label) == (1.15, "entered")
    with pytest.raises(ValueError, match="choose from all, last 3"):
        decide(Pick("last 4"), options)


def test_numpy_text_and_plain_text_have_the_same_hash():
    # a saved run reads its text back as plain strings, and some pandas versions keep numpy's own
    plain, other = (pd.DataFrame({"id": pd.Series([kind("P1"), kind("P2")], dtype=object)}) for kind in (str, np.str_))
    assert content_hash(plain) == content_hash(other)
