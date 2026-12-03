from __future__ import annotations

import pytest

from madoc.contracts.agents import ComponentSemantics, DocstringResult, InvalidOutputError, SemanticArtifact
from madoc.orchestration.validation import validate_artifact, validate_docstring

T = ("x::a.py::A", "x::a.py::B")


def art(ids, file_id="x::a.py", **kw):
    return SemanticArtifact(file_id, "p", tuple(ComponentSemantics(i, {"n": n}) for n, i in enumerate(ids)), **kw)


def test_wrong_file_rejected():
    with pytest.raises(InvalidOutputError):
        validate_artifact(art(T, file_id="x::b.py"), "x::a.py", T, final_attempt=True)


def test_unexpected_dropped_order_normalised_duplicates_first_wins():
    out = validate_artifact(art(["x::a.py::B", "x::a.py::Z", "x::a.py::A", "x::a.py::B"]), "x::a.py", T,
                            final_attempt=False)
    assert [c.component_id for c in out.components] == list(T)
    assert out.component("x::a.py::B").data == {"n": 0}
    assert out.metadata["unexpected_components"] == ["x::a.py::Z"]


def test_missing_targets_retry_then_accept_on_final_attempt():
    with pytest.raises(InvalidOutputError):
        validate_artifact(art(["x::a.py::A"]), "x::a.py", T, final_attempt=False)
    out = validate_artifact(art(["x::a.py::A"], metadata={"keep": 1}), "x::a.py", T, final_attempt=True)
    assert out.metadata["missing_components"] == ["x::a.py::B"]
    assert out.metadata["keep"] == 1


def test_zero_target_artifact_is_valid():
    out = validate_artifact(art([]), "x::a.py", (), final_attempt=False)
    assert out.components == ()


@pytest.mark.parametrize("raw,clean", [
    ("  Do a thing.  ", "Do a thing."),
    ('"""Do a thing."""', "Do a thing."),
    ("'''\n  Do a thing.\n'''", "Do a thing."),
])
def test_docstring_normalisation(raw, clean):
    assert validate_docstring(DocstringResult("c", raw), "c", 100).docstring == clean


@pytest.mark.parametrize("result", [
    DocstringResult("other", "fine"),
    DocstringResult("c", "   "),
    DocstringResult("c", 'has """ inside'),
    DocstringResult("c", "x" * 101),
])
def test_docstring_rejected(result):
    with pytest.raises(InvalidOutputError):
        validate_docstring(result, "c", 100)


def test_agent_owned_docstring_is_kept_as_given():
    """The team's extractor decides usability; their runs keep a triple quote inside."""
    raw = 'Sign data.\n\nExample: f("""x""")'
    assert validate_docstring(DocstringResult("c", raw), "c", 100, agent_owned=True).docstring == raw
    for bad in (DocstringResult("other", "fine"), DocstringResult("c", "  "), DocstringResult("c", "x" * 101)):
        with pytest.raises(InvalidOutputError):
            validate_docstring(bad, "c", 100, agent_owned=True)
