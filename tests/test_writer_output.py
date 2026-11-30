import ast
from pathlib import Path, PurePosixPath
from textwrap import dedent

import pytest

from preprocessing.cleaner import clean_source
from preprocessing.discovery import FileRole, SourceFile
from preprocessing.parser import parse_file
from writer.insertion import InsertionError, insert_docstring
from writer.response import ResponseError, extract_docstring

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
MULTILINE = "Do it.\n\nArgs:\n    x: A value.\n        More about it."


def insert(source: str, name: str, docstring: str = "Do it.") -> str:
    source = dedent(source)
    cleaned = clean_source(source)
    metadata = parse_file(FILE, source, cleaned)
    [component] = [
        c for c in metadata.components if c.component_id == f"demo::mod.py::{name}"
    ]
    return insert_docstring(cleaned.text, component, docstring)


# Responses


@pytest.mark.parametrize(
    "response",
    [
        MULTILINE,
        f"\n  {MULTILINE}  \n",
        f'"""{MULTILINE}"""',
        f"'''{MULTILINE}\n'''",
        f'r"""{MULTILINE}"""',
        f"```\n{MULTILINE}\n```",
        f'```python\n"""{MULTILINE}\n"""\n```',
        '    """Do it.\n\n    Args:\n        x: A value.\n            More about it.\n    """',
    ],
)
def test_wrapping_is_removed(response):
    assert extract_docstring(response) == MULTILINE


def test_examples_inside_a_docstring_are_kept():
    text = "Do it.\n\nExample:\n    ```python\n    def f(): ...\n    ```"

    assert extract_docstring(text) == text


@pytest.mark.parametrize(
    "text",
    [
        "Class A: stores a value.",
        "class of values that can be stored.",
        "Define a function.",
        "def is a keyword.",
        "@property values are cached.",
        "Do it.\n\nExample:\n    class A:\n        pass",
    ],
)
def test_sentences_are_not_mistaken_for_code(text):
    assert extract_docstring(text) == text


def test_other_mistakes_are_kept_for_the_evaluation():
    text = "Here is the docstring:\n\n**Do it.**"

    assert extract_docstring(text) == text


@pytest.mark.parametrize(
    "response",
    [
        "",
        "  \n",
        '""""""',
        "```\n\n```",
        "def f():\n    '''Do it.'''\n",
        "class A: ...",
        # Methods are often indented, as they are in the class.
        "    def f(self):\n        '''Do it.'''\n",
        "    @property\n    def f(self):\n        '''Do it.'''\n        return 1\n",
        "```python\n    @property\n    def f(self):\n        return 1\n```",
        # Sometimes the first line is not indented, but the others are.
        "@property\n    def f(self):\n        '''Do it.'''\n        return 1\n",
        # The code does not have to be valid.
        "class A(Base[str]):\n    Attributes:\n        x: A value.",
        "@a.b(1)\n@c\n    async def f(\n        self,\n    ):\n    Do it.",
        "def f(self) -> int:\nDo it.",
    ],
)
def test_unusable_responses_are_errors(response):
    with pytest.raises(ResponseError):
        extract_docstring(response)


# Insertion


def test_docstring_is_added_to_the_right_component():
    source = """\
        def f(x): return x
        class A:
            def f(self, x):
                # Comment
                return x
        """

    assert insert(source, "A.f", MULTILINE) == dedent(
        '''\
        def f(x): return x
        class A:
            def f(self, x):
                # Comment
                """Do it.

                Args:
                    x: A value.
                        More about it.
                """
                return x
        '''
    )


def test_placeholder_is_replaced():
    assert insert('class A:\n    """Old."""  # why\n', "A") == (
        'class A:\n    """Do it."""  # why\n'
    )


def test_pass_in_the_original_code_is_kept():
    assert insert("class A:\n    pass\n", "A") == (
        'class A:\n    """Do it."""\n    pass\n'
    )


@pytest.mark.parametrize(
    ("source", "name", "expected"),
    [
        ("def f(): return 1\n", "f", 'def f():\n    """Do it."""\n    return 1\n'),
        ("def f(): a(); b()\n", "f", 'def f():\n    """Do it."""\n    a(); b()\n'),
        (
            "def f(\n    x,\n): return x\n",
            "f",
            'def f(\n    x,\n):\n    """Do it."""\n    return x\n',
        ),
        (
            "class A:\n    def f(self): ...\n",
            "A.f",
            'class A:\n    def f(self):\n        """Do it."""\n        ...\n',
        ),
        ('class A: """Old."""\n', "A", 'class A:\n    """Do it."""\n'),
        (
            "class A:\n    @property\n    @cache\n    def f(self): ...\n",
            "A",
            'class A:\n    """Do it."""\n    @property\n    @cache\n'
            "    def f(self): ...\n",
        ),
        ("def f():\n\treturn 1\n", "f", 'def f():\n\t"""Do it."""\n\treturn 1\n'),
        ("def é(): return 'ñ'\n", "é", "def é():\n    \"\"\"Do it.\"\"\"\n    return 'ñ'\n"),
    ],
)
def test_unusual_layouts(source, name, expected):
    assert insert(source, name) == expected


def test_repeated_names_use_the_right_definition():
    source = "def f(): return 1\ndef f():\n    return 2\n"

    assert insert(source, "f@2") == (
        'def f(): return 1\ndef f():\n    """Do it."""\n    return 2\n'
    )


@pytest.mark.parametrize(
    "docstring",
    [
        'Ends with a quote "',
        'Has """ inside.',
        'Ends with three quotes """',
        'Ends with a backslash and a quote \\\\"',
        'Four quotes """" and two ""',
        '"""',
        "Ends with a backslash \\",
        r"Has \n, \d and \\ in it.",
        "Unicode: é 🎉",
        "Control characters: \r \b \x00 end",
        "Other line separators:\n\nOne\u2028two\x85three",
        'First.\n\nLast line has a quote "',
        "First.\n\n    Indented more.\nLess.",
    ],
)
def test_special_characters_stay_the_same(docstring):
    result = insert("def f():\n    return 1\n", "f", docstring)

    assert ast.get_docstring(ast.parse(result).body[0]) == docstring


def test_spaces_that_cannot_be_seen_are_tidied():
    result = insert("def f():\n    return 1\n", "f", "First.\n   \n\tTab\n  \nEnd.")

    assert result == (
        'def f():\n    """First.\n\n            Tab\n\n    End.\n    """\n    return 1\n'
    )


def test_component_that_does_not_match_the_source_is_an_error():
    source = "def f(): ...\n"
    cleaned = clean_source(source)
    [component] = parse_file(FILE, source, cleaned).components

    with pytest.raises(InsertionError, match="not in the source"):
        insert_docstring("x = 1\ndef f(): ...\n", component, "Do it.")
