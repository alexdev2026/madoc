"""Add a docstring to cleaned source without changing its code."""

import ast
import inspect
import io
import re

from preprocessing.metadata import ClassComponent, FunctionComponent
from preprocessing.source import SourceError, parse_source

# Three or more quotes in a row, or any at the end.
QUOTES_TO_ESCAPE = re.compile(r'"{3,}|"+\Z')
# Python changes some of these when it reads a file, such as "\r". New lines are
# the only ones that are written as they are, because tabs are expanded first.
CONTROL_CHARACTER = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")


class InsertionError(Exception):
    """The docstring could not be added without changing the code."""


def insert_docstring(
    source: str, component: ClassComponent | FunctionComponent, docstring: str
) -> str:
    """Return a file's cleaned source with a docstring added to one component.

    If cleaning left a `pass` in place of the original docstring, it is removed.
    Tabs become spaces, and lines that only have spaces become empty. The result
    is checked, so the only difference is the docstring.
    """
    docstring = "\n".join(
        line if line.strip() else ""
        for line in inspect.cleandoc(docstring).split("\n")
    )
    tree = parse_source(source)
    node = _find_node(tree, component)
    first = node.body[0]
    if component.placeholder_added and not isinstance(first, ast.Pass):
        raise InsertionError(f"the pass in {component.component_id} is missing")

    # Only split on "\n", which is how Python counts lines.
    lines = list(io.StringIO(source))
    start = _offset(lines, first.lineno, first.col_offset)
    if first.lineno == node.lineno or _starts_on_header(lines, first):
        # The body is on the same line as the header, as in `def f(): return 1`.
        header = lines[node.lineno - 1]
        indent = header[: len(header) - len(header.lstrip())] + "    "
        before = source[:start].rstrip(" \t") + "\n" + indent
    else:
        indent = lines[first.lineno - 1][: first.col_offset]
        before = source[:start]
    # A decorated class or function starts at its first decorator.
    if isinstance(first, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
        if first.decorator_list:
            line = min(item.lineno for item in first.decorator_list)
            start = _offset(lines, line, 0) + len(indent)
            before = source[:start]

    literal = _to_literal(docstring, indent)
    if component.placeholder_added:
        end = _offset(lines, first.end_lineno, first.end_col_offset)
        result = before + literal + source[end:]
    else:
        result = before + literal + "\n" + indent + source[start:]

    _check_result(result, tree, node, component.placeholder_added, docstring)
    return result


def _find_node(
    tree: ast.Module, component: ClassComponent | FunctionComponent
) -> ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
            and node.name == component.name
            and min([node.lineno, *(item.lineno for item in node.decorator_list)])
            == component.lines.cleaned_start
        ):
            return node
    raise InsertionError(f"{component.component_id} is not in the source")


def _offset(lines: list[str], line: int, byte_offset: int) -> int:
    """Convert an `ast` position, which counts UTF-8 bytes, to a text position."""
    before = lines[line - 1].encode()[:byte_offset].decode()
    return sum(len(item) for item in lines[: line - 1]) + len(before)


def _starts_on_header(lines: list[str], first: ast.stmt) -> bool:
    """Check whether something comes before the body on its first line."""
    before = lines[first.lineno - 1].encode()[: first.col_offset].decode()
    return bool(before.strip())


def _to_literal(docstring: str, indent: str) -> str:
    """Write a docstring as code, with each line indented."""
    text = docstring.replace("\\", "\\\\")
    # These quotes would end the docstring too early.
    text = QUOTES_TO_ESCAPE.sub(lambda match: '\\"' * len(match[0]), text)
    text = CONTROL_CHARACTER.sub(lambda match: f"\\x{ord(match[0]):02x}", text)
    first, *rest = text.split("\n")
    if not rest:
        return f'"""{first}"""'
    indented = [indent + line if line else "" for line in rest]
    return "\n".join([f'"""{first}', *indented, f'{indent}"""'])


def _check_result(
    result: str,
    tree: ast.Module,
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
    placeholder_added: bool,
    docstring: str,
) -> None:
    try:
        actual = parse_source(result)
    except SourceError as error:
        raise InsertionError(f"the result is not valid code: {error}") from error

    if placeholder_added:
        node.body.pop(0)
    # Use the docstring from the result, since its indentation is different,
    # but check that Python reads it as the same text.
    added = [
        item.body[0]
        for item in ast.walk(actual)
        if isinstance(item, type(node))
        and item.name == node.name
        and ast.get_docstring(item) is not None
        and ast.get_docstring(item) == docstring
    ]
    for statement in added:
        node.body.insert(0, statement)
        if ast.dump(actual) == ast.dump(tree):
            return
        node.body.pop(0)
    raise InsertionError("adding the docstring changed the code")
