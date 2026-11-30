from pathlib import Path, PurePosixPath
from textwrap import dedent

import pytest

from evaluation.google_style import parse_docstring
from evaluation.static_checks import Counts, check_docstring
from preprocessing.cleaner import clean_source
from preprocessing.discovery import FileRole, SourceFile
from preprocessing.parser import parse_file

FILE = SourceFile(
    file_id="demo::mod.py",
    repository_id="demo",
    path=Path("/demo/mod.py"),
    relative_path=PurePosixPath("mod.py"),
    role=FileRole.SOURCE,
    is_package=False,
    module_name="mod",
    source_root=PurePosixPath("."),
)
GOOD = """\
Do something useful.

A longer description: it has a colon.

Args:
    x (Callable[[int], str]): A function.
        More about it: even with a colon.
    *args: Other values.
    **kwargs (dict[str, int], optional): Options.

Returns:
    dict: The result, such as:

    the first value.

Raises:
    ValueError: If x is wrong.
    errors.CustomError, TypeError: If y is wrong.

Example:
    >>> do(1)
    Returns: 1
"""


def check(code: str, docstring: str):
    """Check a docstring for the last component in some code."""
    code = dedent(code)
    component = parse_file(FILE, code, clean_source(code)).components[-1]
    return check_docstring(dedent(docstring).strip(), component)


# Google style


def test_correct_docstring():
    parsed = parse_docstring(GOOD)

    assert parsed.problems == []
    assert parsed.summary == "Do something useful."
    assert parsed.names_in("Args") == ["x", "*args", "**kwargs"]
    assert parsed.names_in("Raises") == [
        "ValueError",
        "errors.CustomError",
        "TypeError",
    ]
    assert parsed.has_section("Returns")
    assert not parsed.has_section("Yields")


@pytest.mark.parametrize(
    "text",
    ["Do it.", "Is it done?", "Do it.\n\nMore text.", "Do it.\n\nNotes:\n    Text."],
)
def test_simple_docstrings_are_correct(text):
    assert parse_docstring(text).problems == []


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("Args:\n    x: A value.", "no_summary"),
        ("Do it", "summary_without_punctuation"),
        ("Do it.\nMore text.", "no_blank_line_after_summary"),
        ("Here is the docstring.", "conversation"),
        ("Do it.\n\n:param x: A value.", "other_docstring_style"),
        ("Do it.\n\nParameters\n----------\nx : int", "other_docstring_style"),
        ("Do it.\n\nIt is **very** useful.", "markdown"),
        ("Do it.\n\n```python\nf()\n```", "markdown"),
        ('"""Do it."""', "quotes"),
        ("Do it.\n\nArguments:\n    x: A value.", "wrong_section_name"),
        ("Do it.\n\nargs:\n    x: A value.", "wrong_section_name"),
        ("Do it.\n\nReturns: A value.", "text_beside_section_name"),
        ("Do it.\n\nText.\nReturns:\n    A value.", "no_blank_line_before_section"),
        ("Do it.\n\nArgs:\nx: A value.", "section_not_indented"),
        ("Do it.\n\nArgs:\n    - x: A value.", "bullet_in_section"),
        ("Do it.\n\nArgs:\n    None", "invalid_item"),
        ("Do it.\n\nArgs:\n\nReturns:\n    A value.", "empty_section"),
        ("Do it.\n\nNote:\n    A.\n\nNote:\n    B.", "repeated_section"),
    ],
)
def test_format_problems(text, problem):
    assert problem in parse_docstring(text).problems


@pytest.mark.parametrize(
    "section",
    [
        "Arguments:\n    x: A value.\n    y: Another.",
        "**Args:**\n    x: A value.\n    y: Another.",
        "## Parameters:\n    x: A value.\n    y: Another.",
        "Args:\nx: A value.\ny: Another.",
        "Args:\n    - `x` (int): A value.\n    - `y`: Another.",
        "Args:\n    * x: A value.\n    * y: Another.",
        "Args:\n    x:\n        A value.\n    y:\n        Another.",
    ],
)
def test_format_mistakes_do_not_hide_parameters(section):
    assert parse_docstring(f"Do it.\n\n{section}").names_in("Args") == ["x", "y"]


def test_hyphens_in_text_are_not_bullets():
    parsed = parse_docstring(
        "Do it.\n\nArgs:\n    x (str): A base64-encoded value.\n"
        "    y: A UTF-8 value - or None.\n    *args: More * values."
    )

    assert parsed.problems == []
    assert parsed.names_in("Args") == ["x", "y", "*args"]


def test_words_in_a_sentence_are_not_sections():
    parsed = parse_docstring("Do it.\n\nreturns: this is a sentence.\nNote that: x.")

    assert parsed.sections == []


def test_text_after_a_section_is_not_part_of_it():
    parsed = parse_docstring("Do it.\n\nArgs:\n    x: A value.\n\nNormal text: here.")

    assert parsed.names_in("Args") == ["x"]
    assert parsed.problems == []


# Parameters


def test_parameters():
    result = check(
        "def f(a, /, b, *args, c=1, **kwargs): ...",
        """\
        Do it.

        Args:
            a: A value.
            args: Others.
            **kwargs: Options.
            made_up: Not a parameter.
        """,
    )

    assert result.parameters == Counts(correct=3, wrong=1, missing=2)
    assert result.parameters.precision == 3 / 4
    assert result.parameters.recall == 3 / 5
    assert result.parameters.f1 == 2 * 3 / (2 * 3 + 1 + 2)


def test_headings_and_none_are_not_made_up_parameters():
    docstring = """\
        Do it.

        Args:
            x: A value.
            None: Nothing else.
            Raises:
                ValueError: If it fails.
            made_up: Not a parameter.
        """

    result = check("def f(x): ...", docstring)
    assert result.parameters == Counts(correct=1, wrong=1)

    # It can still be the name of a real parameter.
    result = check("def f(x, Raises): ...", docstring)
    assert result.parameters == Counts(correct=2, wrong=1)


def test_receivers_are_not_parameters():
    code = "class A:\n    def f(self, x): ..."

    for names in ("x: A value.", "self: The object.\n    x: A value."):
        result = check(code, f"Do it.\n\nArgs:\n    {names}")
        assert result.parameters == Counts(correct=1)


def test_self_is_a_parameter_of_a_plain_function():
    result = check("def f(self): ...", "Do it.")

    assert result.parameters == Counts(missing=1)


def test_function_without_parameters_has_no_score():
    result = check("def f(): ...", "Do it.")

    assert result.parameters == Counts()
    assert result.parameters.precision is None
    assert result.parameters.recall is None
    assert result.parameters.f1 is None


def test_counts_can_be_added():
    assert Counts(1, 2, 3) + Counts(4, 5, 6) == Counts(5, 7, 9)


def test_only_the_format_is_checked_for_classes():
    result = check(
        "class A:\n    x = 1", "Store a value.\n\nArgs:\n    made_up: A value."
    )

    assert result.is_google_style
    assert result.parameters is None
    assert result.exceptions_expected == 0
    assert result.returns_correct is None


# Exceptions


@pytest.mark.parametrize(
    ("body", "found", "expected"),
    [
        ("raise ValueError", 1, 1),
        ("raise errors.ValueError()", 1, 1),
        ("raise KeyError", 0, 1),
        ("raise ValueError\n    raise ValueError()\n    raise KeyError", 1, 2),
        ("raise make_error()", 0, 0),
        ("raise MyError.create()", 0, 0),
        ("error = ValueError()\n    raise error", 0, 0),
        ("pass", 0, 0),
    ],
)
def test_exceptions(body, found, expected):
    result = check(
        f"def f():\n    {body}\n",
        "Do it.\n\nRaises:\n    ValueError: If it fails.\n    OSError: Another.",
    )

    assert (result.exceptions_found, result.exceptions_expected) == (found, expected)


# Returns and yields

RETURNS = "Do it.\n\nReturns:\n    A value."
YIELDS = "Do it.\n\nYields:\n    A value."


@pytest.mark.parametrize(
    ("code", "with_returns", "with_yields", "with_neither"),
    [
        ("def f(): return 1", True, False, False),
        ("def f(): yield 1", False, True, False),
        ("def f(): pass", False, False, True),
        ("def f() -> None: ...", False, False, True),
        # There is no clear answer for a stub.
        ("def f() -> int: ...", None, None, None),
        ("class A:\n    @property\n    def f(self): return 1", True, False, True),
        ("class A:\n    def __init__(self): self.x = 1", False, False, True),
    ],
)
def test_return_and_yield_sections(code, with_returns, with_yields, with_neither):
    assert check(code, RETURNS).returns_correct is with_returns
    assert check(code, YIELDS).returns_correct is with_yields
    assert check(code, "Do it.").returns_correct is with_neither

    # The rules are the same for these docstrings.
    for docstring in (RETURNS, YIELDS, "Do it."):
        result = check(code, docstring)
        assert result.returns_strict is result.returns_correct


@pytest.mark.parametrize(
    ("code", "summary", "expected"),
    [
        ("def f(): return 1", "Return a value.", True),
        ("def f(): return 1", "Returns a value.", True),
        ("def f(): return 1", "returns a value.", True),
        ("def f(): yield 1", "Yield values.", True),
        ("def f(): yield 1", "Yields values.", True),
        # Using the wrong word, or another word that starts the same way.
        ("def f(): return 1", "Yields a value.", False),
        ("def f(): yield 1", "Returns values.", False),
        ("def f(): return 1", "Returning a value.", False),
        ("def f(): return 1", "Get and return a value.", False),
    ],
)
def test_summary_can_replace_a_section(code, summary, expected):
    result = check(code, summary)

    assert result.returns_correct is expected
    assert result.returns_strict is False


def test_summary_does_not_excuse_a_wrong_section():
    for code, docstring in (
        ("def f(): return 1", "Returns a value.\n\nYields:\n    A value."),
        ("def f(): yield 1", "Yields values.\n\nReturns:\n    A value."),
        ("def f(): pass", "Returns it.\n\nReturns:\n    A value."),
    ):
        assert check(code, docstring).returns_correct is False


@pytest.mark.parametrize(
    "section",
    [
        "Returns:\n    None",
        "Returns:\n    `None`",
        "Returns: None",
        "Returns:\n    None: This only prints a message.",
        "Returns:\n    None. The result is saved to a file.",
        "Returns:\n    None after it has stopped.",
    ],
)
def test_section_can_say_that_nothing_is_returned(section):
    for code in ("def f(): pass", "def f() -> None: ..."):
        result = check(code, f"Do it.\n\n{section}")
        assert result.returns_correct is True
        assert result.returns_strict is False


@pytest.mark.parametrize(
    "text",
    [
        "The created node.",
        "str: The text.",
        "NoneType: Nothing.",
        "None or str: The text.",
        "`None` or a string.",
        "None, or a string.",
        "None | str: The text.",
        "None if it fails, otherwise the text.",
    ],
)
def test_section_cannot_claim_a_value_that_is_not_returned(text):
    result = check("def f(): pass", f"Do it.\n\nReturns:\n    {text}")

    assert result.returns_correct is False


def test_yields_none_is_not_accepted():
    result = check("def f(): pass", "Do it.\n\nYields:\n    None")

    assert result.returns_correct is False
