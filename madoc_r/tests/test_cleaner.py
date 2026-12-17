import ast
from textwrap import dedent

import pytest

from preprocessing.cleaner import CleaningError, clean_source, encode_cleaned
from preprocessing.source import SourceError, read_source


def clean(source: str) -> str:
    return clean_source(dedent(source)).text


def test_removes_docstrings_and_blank_lines_but_keeps_comments():
    source = '''\
        """Module docstring."""

        # Block comment

        class Greeter:
            """Class docstring.

            With a second paragraph.
            """

            #: Attribute comment
            name = "x"  # Inline comment

            async def greet(self):
                """Method docstring."""

                def inner():
                    "Nested docstring."
                    return 1

                return inner()
        '''

    assert clean(source) == dedent(
        """\
        # Block comment
        class Greeter:
            #: Attribute comment
            name = "x"  # Inline comment
            async def greet(self):
                def inner():
                    return 1
                return inner()
        """
    )


def test_records_each_removed_docstring():
    result = clean_source(
        dedent(
            '''\
            """Module."""
            class A:
                """Class.

                Details:
                    Indented.
                """
                @property
                def b(self):
                    """Method."""
                    return 1
            '''
        )
    )

    assert [(d.owner, d.owner_line, d.text) for d in result.docstrings] == [
        ("", 0, "Module."),
        ("A", 2, "Class.\n\nDetails:\n    Indented."),
        ("A.b", 9, "Method."),
    ]


def test_repeated_names_have_different_lines():
    result = clean_source('def f():\n    "One"\ndef f():\n    "Two"\n')

    assert [(d.owner, d.owner_line) for d in result.docstrings] == [("f", 1), ("f", 3)]


def test_finds_docstrings_inside_other_blocks():
    source = """\
        if True:
            def f():
                "Docstring"
                return 1
        """

    assert clean(source) == "if True:\n    def f():\n        return 1\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('class A:\n    """Doc"""\n', "class A:\n    pass\n"),
        ('class A: """Doc"""\n', "class A: pass\n"),
        ('def f():\n    """Doc"""  # why\n', "def f():\n    pass  # why\n"),
        ('def f():\n    """Doc"""\n    # why\n', "def f():\n    pass\n    # why\n"),
        ('def f(): """Doc""";\n', "def f(): pass;\n"),
    ],
)
def test_docstring_only_body_becomes_pass(source, expected):
    result = clean_source(source)

    assert result.text == expected
    assert result.docstrings[0].placeholder_added


def test_next_string_does_not_become_the_docstring():
    result = clean_source('def f():\n    "Doc"\n    "Other string"\n    return 1\n')

    assert result.text == 'def f():\n    pass\n    "Other string"\n    return 1\n'
    assert result.docstrings[0].placeholder_added
    assert ast.get_docstring(ast.parse(result.text).body[0]) is None


def test_module_with_only_a_docstring_becomes_empty():
    result = clean_source('"""Doc"""')

    assert result.text == ""
    assert result.line_map == ()
    assert not result.docstrings[0].placeholder_added


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('def f(): "Doc"; return 1\n', "def f(): return 1\n"),
        ('def f():\n    "Doc";\n    return 1\n', "def f():\n    return 1\n"),
        ('def f():\n    "Doc" ; \\\n    x = 1\n', "def f():\n    x = 1\n"),
        ('def f():\n    "Doc"  # why\n    x = 1\n', "def f():\n    # why\n    x = 1\n"),
        ('def f():\n    ("A"\n     "B")\n    x = 1\n', "def f():\n    x = 1\n"),
        ('def f():\n    "A" \\\n    "B"\n    x = 1\n', "def f():\n    x = 1\n"),
        ('"Doc"; import os\n', "import os\n"),
    ],
)
def test_unusual_docstring_layouts(source, expected):
    assert clean_source(source).text == expected


def test_positions_are_correct_after_non_ascii_text():
    assert clean_source('def é(): "ñ→🎉"; return "é"\n').text == 'def é(): return "é"\n'


@pytest.mark.parametrize(
    "source",
    [
        'x = """a\n\n\nb"""\n',
        'x = f"""a\n\n{1}\n\nb"""\n',
        'x = f"""a{f"""\n\n"""}\n\nb"""\n',
        'x = t"""a\n\n{1}\n\nb"""\n',
        'class A:\n    x = 1\n    """Attribute\n\n    string."""\n',
        'def f():\n    f"""Not a\n\n    docstring."""\n',
        'def f():\n    b"Not a docstring."\n',
    ],
)
def test_strings_that_are_not_docstrings_are_unchanged(source):
    assert clean_source(source).text == source


def test_blank_line_after_a_backslash_is_kept():
    source = "x = 1 + 2 \\\n\ny = 3\n"

    assert clean_source(source).text == source


def test_blank_line_after_a_comment_ending_in_a_backslash_is_removed():
    assert clean_source("# a\\\n\nx = 1\n").text == "# a\\\nx = 1\n"


def test_whitespace_form_feeds_and_windows_line_endings():
    assert clean_source("x = 1\r\n  \t\r\n\f\r\ny = 2\r\n").text == "x = 1\ny = 2\n"


def test_form_feed_inside_a_string_does_not_shift_lines():
    source = 'x = "\f"\ndef f():\n    "Doc"\n    return 1\n'

    assert clean_source(source).text == 'x = "\f"\ndef f():\n    return 1\n'


def test_missing_final_newline_is_kept():
    assert clean_source("x = 1\n\ny = 2").text == "x = 1\ny = 2"


def test_line_map_points_to_the_original_lines():
    source = dedent(
        '''\
        """Module."""

        import os

        def f():
            """Doc

            more
            """  # why

            return os
        class A:
            """Doc

            more
            """
        '''
    )
    result = clean_source(source)

    assert result.text.splitlines() == [
        "import os",
        "def f():",
        "    # why",
        "    return os",
        "class A:",
        "    pass",
    ]
    assert result.line_map == (3, 5, 9, 11, 12, 13)


def test_cleaning_twice_changes_nothing_more():
    once = clean('"""Doc"""\n\nclass A:\n    """Doc"""\n\n\nx = 1\n')

    assert clean_source(once).text == once


def test_comment_inside_a_docstring_expression_is_reported_not_lost():
    with pytest.raises(CleaningError, match="comments"):
        clean_source('def f():\n    ("a"  # why\n     "b")\n    return 1\n')


@pytest.mark.parametrize("source", ["print 'python 2'\n", "def f(:\n", "x = '\0'\n"])
def test_invalid_source_is_an_error(source):
    with pytest.raises(SourceError):
        clean_source(source)


def test_declared_encoding_is_preserved(tmp_path):
    path = tmp_path / "latin.py"
    path.write_bytes('# coding: latin-1\n\nx = "é"\n'.encode("latin-1"))

    source = read_source(path)
    data = encode_cleaned(clean_source(source.text), source)

    assert data == '# coding: latin-1\nx = "é"\n'.encode("latin-1")


def test_byte_order_mark_is_preserved(tmp_path):
    path = tmp_path / "bom.py"
    path.write_bytes(b"\xef\xbb\xbf\nx = 1\n")

    source = read_source(path)

    assert encode_cleaned(clean_source(source.text), source) == b"\xef\xbb\xbfx = 1\n"


def test_comment_that_would_become_an_encoding_is_reported(tmp_path):
    path = tmp_path / "moved.py"
    path.write_text("#!/usr/bin/env python\n\n# coding: latin-1\nx = 1\n")
    source = read_source(path)

    with pytest.raises(CleaningError, match="encoding"):
        encode_cleaned(clean_source(source.text), source)


def test_undecodable_file_is_an_error(tmp_path):
    path = tmp_path / "bad.py"
    path.write_bytes(b'x = "\xff"\n')

    with pytest.raises(SourceError, match="decode"):
        read_source(path)
