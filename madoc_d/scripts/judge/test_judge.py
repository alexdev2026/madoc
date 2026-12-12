"""Offline tests of the judge pipeline (no network, no `anthropic` package needed).

    .venv/bin/python -m pytest -q scripts/judge
"""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # noqa: E402
import build_inputs  # noqa: E402
import judge  # noqa: E402
import select_subset  # noqa: E402
from prompt import CRITERIA, RUBRIC  # noqa: E402

REAL_RESULTS = Path(__file__).resolve().parents[3] / "greatlakes-results/sample-final/work/results/sample"


# ---------------------------------------------------------------- fake Claude client

class FakeMessage:
    def __init__(self, params, broken=False):
        self.params = params
        self.broken = broken
        self._request_id = "req_fake"

    def to_dict(self):
        schema = self.params["output_config"]["format"]["schema"]
        names = schema["properties"]["scores"]["required"]
        text = self.params["messages"][0]["content"][1]["text"]
        h = int(hashlib.sha256(text.encode()).hexdigest(), 16)
        reply = {"factual_errors": [{"claim": "x", "evidence": "y"}] * (h % 2), "justification": "ok",
                 "scores": {n: 1 + (h >> i) % 5 for i, n in enumerate(names)}}
        return {"model": self.params["model"], "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "{not json" if self.broken else json.dumps(reply)}],
                "usage": {"input_tokens": 100, "output_tokens": 50, "cache_creation_input_tokens": 1000,
                          "cache_read_input_tokens": 0}}


class FakeClient:
    def __init__(self, break_first=0):
        self.sent = []
        self.break_first = break_first
        self._batches = {}
        outer = self

        class Batches:
            def create(self, requests):
                bid = f"msgbatch_{len(outer._batches)}"
                outer._batches[bid] = list(requests)
                outer.sent += list(requests)
                return SimpleNamespace(id=bid, processing_status="in_progress")

            def retrieve(self, bid):
                return SimpleNamespace(processing_status="ended")

            def results(self, bid):
                for r in outer._batches[bid]:
                    yield SimpleNamespace(custom_id=r["custom_id"], result=SimpleNamespace(
                        type="succeeded", message=FakeMessage(r["params"])))

        class Messages:
            batches = Batches()

            def create(self, **params):
                outer.sent.append(params)
                return FakeMessage(params, broken=len(outer.sent) <= outer.break_first)

        self.messages = Messages()


# ---------------------------------------------------------------- fixtures

def item(cid, uses, candidates):
    return {"component_id": cid, "repository": cid.split("::")[0], "path": cid.split("::")[1], "kind": "function",
            "qualified_name": cid.rsplit("::", 1)[1], "parent_signature": None, "code": "def f(x):\n    return g(x)",
            "code_lines": 2, "code_tokens_est": 10, "dependencies": [
                {"component_id": "R::b.py::g", "where": "other_file", "path": "b.py", "qualified_name": "g",
                 "kind": "function", "called": True, "truncated": False, "source": "def g(x):\n    return x"}] if uses else [],
            "deps_other_file": int(uses), "deps_other_files_n_files": int(uses), "deps_same_file": 0,
            "deps_omitted": [], "deps_truncated": 0, "context_tokens_est": 5, "uses_other_files": uses,
            "candidates": candidates}


@pytest.fixture
def inputs(tmp_path):
    ok = lambda s: {"docstring": f"Docstring by {s}.", "error": None}  # noqa: E731
    items = [
        item("R::a.py::f1", True, {"Baseline 1": {"docstring": None, "error": "code instead of a docstring"},
                                    "MADoc-D": ok("MADoc-D"), "Original docstring": ok("orig")}),
        item("R::a.py::f2", False, {"Baseline 1": ok("B1"), "MADoc-D": ok("MADoc-D"), "Original docstring": ok("orig")}),
        item("R::a.py::f3", True, {"Baseline 1": ok("B1"), "MADoc-D": ok("MADoc-D"), "Original docstring": ok("orig")}),
    ]
    path = tmp_path / "inputs.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in items))
    return path


def prepare(inputs, run_dir, *extra):
    assert judge.main(["prepare", str(inputs), str(run_dir), "--model", "claude-haiku-5-5", *extra]) == 0


# ---------------------------------------------------------------- tests

def test_prepare_is_blinded_and_skips_unusable(inputs, tmp_path):
    run = tmp_path / "run"
    prepare(inputs, run)
    requests = judge.read_jsonl(run / "requests.jsonl")
    key = judge.read_jsonl(run / "key.jsonl")
    assert len(key) == 9 and len(requests) == 8
    assert len({k["custom_id"] for k in key}) == 9
    text = json.dumps(requests)
    for name in ("Baseline", "MADoc", "Original docstring"):
        assert name not in text.replace("Docstring by MADoc-D", "").replace("Docstring by B1", "")
    p = requests[0]["params"]
    assert p["system"][0]["text"] == RUBRIC
    assert p["thinking"] == {"type": "disabled"}
    for r in requests:
        k = next(k for k in key if k["custom_id"] == r["custom_id"])
        props = r["params"]["output_config"]["format"]["schema"]["properties"]["scores"]["required"]
        assert ("repository_awareness" in props) == k["uses_other_files"]


def test_sonnet_turns_thinking_off_with_between_tools(inputs, tmp_path):
    assert judge.main(["prepare", str(inputs), str(tmp_path / "s"), "--model", "claude-sonnet-5-5"]) == 0
    assert judge.read_jsonl(tmp_path / "s/requests.jsonl")[0]["params"]["thinking"] == {"type": "between_tools"}


def test_run_needs_yes(inputs, tmp_path):
    run = tmp_path / "run"
    prepare(inputs, run)
    client = FakeClient()
    assert judge.main(["run", str(run), "--mode", "sync"], client) == 1
    assert client.sent == []


def test_sync_run_is_resumable_and_retries_unparsed(inputs, tmp_path):
    run = tmp_path / "run"
    prepare(inputs, run)
    client = FakeClient(break_first=1)
    assert judge.main(["run", str(run), "--mode", "sync", "--max", "3", "--yes"], client) == 0
    assert len(client.sent) == 3 and len(judge.done_ids(run)) == 2
    judge.main(["run", str(run), "--mode", "sync", "--yes"], client)
    assert len(judge.done_ids(run)) == 8 and len(client.sent) == 9  # 8 + the one bad reply resent
    judge.main(["run", str(run), "--mode", "sync", "--yes"], client)
    assert len(client.sent) == 9
    assert judge.main(["cost", str(run), "--project", "1500"]) == 0


def test_batch_run_collects(inputs, tmp_path):
    run = tmp_path / "run"
    prepare(inputs, run)
    client = FakeClient()
    judge.main(["run", str(run), "--mode", "batch", "--yes"], client)
    assert len(judge.done_ids(run)) == 0  # submitted, not collected
    judge.main(["run", str(run), "--mode", "batch", "--yes"], client)  # collects, nothing left to send
    assert len(judge.done_ids(run)) == 8 and len(client.sent) == 8


def test_analysis_counts_failures_as_one(inputs, tmp_path):
    run = tmp_path / "run"
    prepare(inputs, run)
    judge.main(["run", str(run), "--mode", "sync", "--yes"], FakeClient())
    scores, meta = analyze.load(run)
    assert scores["R::a.py::f1"]["Baseline 1"] == {**{c: 1 for c in CRITERIA}, "errors": None, "failed": True, "overall": 1.0, "words": None}
    assert "repository_awareness" not in scores["R::a.py::f2"]["MADoc-D"]
    assert meta == {"R::a.py::f1": True, "R::a.py::f2": False, "R::a.py::f3": True}
    text = analyze.report([run], run, run)  # a run agrees perfectly with itself
    assert "All components (an unusable reply scores 1): 3 components" in text
    assert "every system gave a usable docstring: 2 components" in text
    assert "same order: yes" in text


def test_statistics():
    assert analyze.weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert analyze.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert analyze.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert analyze.ranks([5, 1, 5]) == [2.5, 1.0, 2.5]


def test_allocation_and_spread():
    assert select_subset.allocate({"a": 50, "b": 30, "c": 1}, 20) == {"a": 11, "b": 8, "c": 1}
    items = [{"kind": "f", "code_tokens_est": i, "component_id": str(i)} for i in range(10)]
    assert [i["code_tokens_est"] for i in select_subset.spread(items, 3)] == [1, 5, 8]


def test_used_components_follows_the_writer_rule(tmp_path):
    db = sqlite3.connect(tmp_path / "score.db")
    db.executescript("""create table files (file_id text, cleaned_source text);
        create table components (component_id text, file_id text, position int, metadata text);
        create table imports (file_id text, position int, metadata text);""")
    def comp(cid, refs, start=1, end=1):
        return {"component_id": cid, "qualified_name": cid.rsplit("::", 1)[1], "kind": "function",
                "lines": {"cleaned_start": start, "cleaned_end": end},
                "references": [{"is_call": True, "targets": [t]} for t in refs]}
    def t(cid):
        return {"file_id": cid.rsplit("::", 1)[0], "component_id": cid}
    rows = [comp("R::a.py::C", [t("R::b.py::h")]),
            comp("R::a.py::C.m", [t("R::a.py::C"), t("R::a.py::C.n"), t("R::b.py::g"), t("R::a.py::helper")]),
            comp("R::a.py::C.n", []), comp("R::a.py::helper", []), comp("R::b.py::g", [], 1, 2), comp("R::b.py::h", [])]
    for i, c in enumerate(rows):
        db.execute("insert into components values (?,?,?,?)", (c["component_id"], c["component_id"].rsplit("::", 1)[0], i, json.dumps(c)))
    db.execute("insert into imports values (?,?,?)", ("R::a.py", 0, json.dumps(
        {"scope_id": "R::a.py::C.m", "resolution": {"targets": [t("R::b.py::h")]}})))
    db.execute("insert into files values ('R::b.py', 'def g():\n    pass\n')")
    db.commit()
    repo = build_inputs.Repo(tmp_path / "score.db")
    other, same = build_inputs.used_components(repo, "R::a.py::C.m")
    assert other == {"R::b.py::g": True, "R::b.py::h": False}  # scoped import counts, not called
    assert same == {"R::a.py::C.n": True, "R::a.py::helper": True}  # not the enclosing class C
    other, same = build_inputs.used_components(repo, "R::a.py::C")  # a class includes its methods
    assert set(other) == {"R::b.py::g", "R::b.py::h"} and set(same) == {"R::a.py::helper"}
    assert build_inputs.context_for(repo, "R::a.py::C.m")["dependencies"][0]["source"] == "def g():\n    pass"


@pytest.mark.skipif(not (REAL_RESULTS / "score.db").exists(), reason="real results not present")
def test_real_data_end_to_end(tmp_path):
    out = tmp_path / "inputs.jsonl"
    assert build_inputs.main([str(REAL_RESULTS), str(out)]) == 0
    items = judge.read_jsonl(out)
    assert len(items) == 300
    usable = {s: sum(1 for i in items if i["candidates"][s]["docstring"]) for s in items[0]["candidates"]}
    assert usable == {"Original docstring": 300, "Baseline 1": 272, "Baseline 2": 274, "MADoc-D": 299}
    run = tmp_path / "run"
    prepare(out, run, "--limit", "4")
    judge.main(["run", str(run), "--mode", "batch", "--yes", "--wait"], FakeClient())
    assert "LLM judge results" in analyze.report([run], None)


def test_candidates_filter_and_merge(inputs, tmp_path):
    prepare(inputs, tmp_path / "main", "--candidates", "Baseline 1", "Original docstring")
    prepare(inputs, tmp_path / "later", "--candidates", "MADoc-D")
    assert {k["candidate"] for k in judge.read_jsonl(tmp_path / "later/key.jsonl")} == {"MADoc-D"}
    for run in ("main", "later"):
        judge.main(["run", str(tmp_path / run), "--mode", "sync", "--yes"], FakeClient())
    scores, _ = analyze.load_many([tmp_path / "main", tmp_path / "later"])
    assert set(scores["R::a.py::f2"]) == {"Baseline 1", "MADoc-D", "Original docstring"}
    assert "Verbosity check" in analyze.report([tmp_path / "main", tmp_path / "later"], None)
    assert judge.main(["prepare", str(inputs), str(tmp_path / "s"), "--model", "claude-sonnet-5-5"]) == 0
    with pytest.raises(SystemExit):
        analyze.load_many([tmp_path / "main", tmp_path / "s"])
