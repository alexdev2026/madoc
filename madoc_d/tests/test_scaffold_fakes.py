"""Scaffold tests: the fake agents behave as documented. PASS today."""

from __future__ import annotations

import pytest

from madoc.contracts.agents import (
    AgentOutput,
    ContextItem,
    DocstringResult,
    ReduceRequest,
    TransientAgentError,
    WorkerRequest,
    WriterRequest,
)
from madoc.contracts.tokens import HeuristicTokenCounter
from madoc.testing.fakes import CrashAfter, FakeReducer, FakeWorker, FakeWriter, SimulatedCrash
from madoc.testing.builders import make_index, random_dag


def _wreq(task_id="worker:x", targets=("x::a.py::f",)):
    return WorkerRequest(task_id, "x::a.py", targets, {}, (ContextItem("target_source", "x::a.py", "src", 0),))


def test_worker_script_then_success():
    w = FakeWorker({"worker:x": [TransientAgentError("boom"), None]})
    with pytest.raises(TransientAgentError):
        w.analyze(_wreq())
    out = w.analyze(_wreq())
    assert out.value.file_id == "x::a.py"
    assert [c.component_id for c in out.value.components] == ["x::a.py::f"]
    assert out.value.components[0].data == {"behavior": "Behavior of x::a.py::f", "n_context_items": 1}
    assert [c.outcome for c in w.calls] == ["TransientAgentError", "ok"]


def test_writer_custom_entry():
    idx = make_index({"a.py": []}, repo_id="x")
    comp = idx.components["x::a.py::f0"]
    w = FakeWriter({"writer:x": [lambda r: AgentOutput(DocstringResult(r.component_id, '"""bad"""'))]})
    req = WriterRequest("writer:x", comp.component_id, comp, ())
    assert w.write(req).value.docstring == '"""bad"""'
    assert w.write(req).value.docstring == "Docstring for f0."


def test_reducer_fits_budget_and_overshoot():
    c = HeuristicTokenCounter()
    items = tuple(ContextItem("component_semantics", f"r{i}", "y" * 300, 1) for i in range(5))
    out = FakeReducer(counter=c).reduce(ReduceRequest("t", "t", items, 50)).value
    assert sum(c.count(i.text) for i in out) <= 50
    big = FakeReducer(counter=c, overshoot=True).reduce(ReduceRequest("t", "t", items, 50)).value
    assert sum(c.count(i.text) for i in big) > 50


def test_crash_after():
    w = CrashAfter(FakeWorker(), 1)
    w.analyze(_wreq())
    with pytest.raises(SimulatedCrash):
        w.analyze(_wreq())
    assert not issubclass(SimulatedCrash, Exception)


def test_builders():
    idx = make_index({"a.py": [], "b.py": ["a.py"], "pkg/__init__.py": ["a.py"]},
                     functions_per_file=2, passthrough=["pkg/__init__.py"])
    assert idx.files["syn::b.py"].internal_dependencies == ("syn::a.py",)
    assert idx.components["syn::a.py::f1"].calls == ("syn::a.py::f0",)
    assert not idx.components_in("syn::pkg/__init__.py")
    assert idx.component_source("syn::a.py::f0").startswith("def f0(")
    d = random_dag(30, seed=1, cycle_pairs=2)
    assert len(d) == 30 and d == random_dag(30, seed=1, cycle_pairs=2)
