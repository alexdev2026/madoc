"""Remove docstrings and blank lines from Python source, and nothing else.

`ast` finds the docstrings, but it has no record of comments or layout, so the
edits are made on the original text. `tokenize` shows which blank lines are
part of a string and must stay. Every result is checked before it is returned.
"""

import ast
import inspect
import io
import tokenize
from dataclasses import dataclass

from preprocessing.source import (
    SourceError,
    SourceText,
    detect_encoding,
    normalize_newlines,
    parse_source,
)

type DocstringOwner = (
    ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
)
type Position = tuple[int, int]  # 1-based line, 0-based character.

STRING_STARTS = {tokenize.FSTRING_START, tokenize.TSTRING_START}
STRING_ENDS = {tokenize.FSTRING_END, tokenize.TSTRING_END}
LAYOUT_TOKENS = {tokenize.NL, tokenize.INDENT, tokenize.DEDENT}


class CleaningError(SourceError):
    """The cleaned source failed a safety check."""


@dataclass(frozen=True)
class RemovedDocstring:
    owner: str  # Dotted name such as "Signer.sign", or "" for the module.
    # Original line of the owner's def or class keyword, or 0 for the module.
    # Names can repeat within a file (as with @overload), but lines cannot.
    owner_line: int
    text: str  # Indentation is normalized, as in inspect.getdoc().
    # True if a `pass` took the docstring's place. It must be removed if a new
    # docstring is inserted.
    placeholder_added: bool


@dataclass(frozen=True)
class CleanedSource:
    text: str
    docstrings: tuple[RemovedDocstring, ...]
    # Original line number of each cleaned line. Cleaned line n is line_map[n - 1].
    line_map: tuple[int, ...]


@dataclass(frozen=True)
class _Line:
    text: str  # Includes its line ending.
    number: int  # Line number in the original source.


@dataclass(frozen=True)
class _Edit:
    start: Position
    end: Position
    replacement: str


def clean_source(text: str) -> CleanedSource:
    """Remove every docstring and every blank line outside a string.

    Raises SourceError if the source cannot be parsed, and CleaningError if
    cleaning would have changed the code or its comments.
    """
    text = normalize_newlines(text)
    tree = parse_source(text)
    tokens = _tokenize(text)
    # Only split on "\n". str.splitlines() also splits on characters that
    # Python does not count as line endings, such as form feeds.
    lines = [_Line(line, n) for n, line in enumerate(io.StringIO(text), start=1)]

    docstrings = []
    edits = []
    for name, owner in _find_owners(tree):
        docstring = ast.get_docstring(owner, clean=False)
        if docstring is None:
            continue
        needs_placeholder = _needs_placeholder(owner)
        docstrings.append(
            RemovedDocstring(
                owner=name,
                owner_line=0 if isinstance(owner, ast.Module) else owner.lineno,
                text=inspect.cleandoc(docstring),
                placeholder_added=needs_placeholder,
            )
        )
        edits.append(_docstring_edit(owner.body[0], needs_placeholder, lines, tokens))
        # Also edit the tree, so it becomes what the cleaned source should
        # parse to.
        owner.body[:1] = [ast.Pass()] if needs_placeholder else []

    lines = _remove_blank_lines(_apply_edits(lines, edits))
    cleaned = "".join(line.text for line in lines)
    _check_result(cleaned, tree, tokens)

    return CleanedSource(
        text=cleaned,
        docstrings=tuple(sorted(docstrings, key=lambda item: item.owner_line)),
        line_map=tuple(line.number for line in lines),
    )


def encode_cleaned(cleaned: CleanedSource, original: SourceText) -> bytes:
    """Encode cleaned source with the encoding of the original file.

    Python only reads an encoding comment on the first two lines. Removing the
    lines above one can move it there, so check that the encoding is unchanged.
    """
    data = cleaned.text.encode(original.encoding)
    try:
        encoding = detect_encoding(data)
    except SyntaxError as error:
        raise CleaningError(f"cleaning broke the file encoding: {error}") from error
    if encoding != original.encoding:
        raise CleaningError(
            f"cleaning changed the encoding from {original.encoding} to {encoding}"
        )
    return data


def _find_owners(tree: ast.Module) -> list[tuple[str, DocstringOwner]]:
    """Return everything that can have a docstring, with its dotted name."""
    owners: list[tuple[str, DocstringOwner]] = [("", tree)]
    # A stack avoids hitting the recursion limit on deeply nested code.
    pending: list[tuple[str, ast.AST]] = [("", tree)]
    while pending:
        parent_name, parent = pending.pop()
        for node in ast.iter_child_nodes(parent):
            name = parent_name
            if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                name = f"{parent_name}.{node.name}" if parent_name else node.name
                owners.append((name, node))
            pending.append((name, node))
    return owners


def _needs_placeholder(owner: DocstringOwner) -> bool:
    """Check whether removing the docstring needs a `pass` in its place."""
    if len(owner.body) == 1:
        return not isinstance(owner, ast.Module)  # Only a module can be empty.
    # Without a `pass`, Python would treat this string as the new docstring.
    following = owner.body[1]
    return (
        isinstance(following, ast.Expr)
        and isinstance(following.value, ast.Constant)
        and isinstance(following.value.value, str)
    )


def _docstring_edit(
    statement: ast.stmt,
    needs_placeholder: bool,
    lines: list[_Line],
    tokens: list[tokenize.TokenInfo],
) -> _Edit:
    start = _to_position(statement.lineno, statement.col_offset, lines)
    end = _to_position(statement.end_lineno, statement.end_col_offset, lines)
    if needs_placeholder:
        return _Edit(start, end, "pass")

    # Remove everything up to the next token, which is a comment, another
    # statement on the same line, or the end of the line. Skip a semicolon.
    following = (token for token in tokens if token.start >= end)
    token = next(following)
    if token.string == ";":
        token = next(following)
    return _Edit(start, token.start, "")


def _to_position(line: int, byte_offset: int, lines: list[_Line]) -> Position:
    """Convert an `ast` position, which counts UTF-8 bytes, to characters."""
    before = lines[line - 1].text.encode()[:byte_offset]
    return line, len(before.decode())


def _apply_edits(lines: list[_Line], edits: list[_Edit]) -> list[_Line]:
    lines = lines.copy()
    # Work backwards so that earlier positions stay correct.
    for edit in sorted(edits, key=lambda item: item.start, reverse=True):
        (first, start), (last, end) = edit.start, edit.end
        before = lines[first - 1].text[:start]
        after = lines[last - 1].text[end:]
        # If only text after the docstring is left, it came from the last line.
        number = first if before.strip() or edit.replacement else last
        lines[first - 1 : last] = [_Line(before + edit.replacement + after, number)]
    return lines


def _remove_blank_lines(lines: list[_Line]) -> list[_Line]:
    tokens = _tokenize("".join(line.text for line in lines))
    protected = _lines_inside_strings(tokens)
    commented = {token.start[0] for token in tokens if token.type == tokenize.COMMENT}

    kept = []
    for number, line in enumerate(lines, start=1):
        # A blank line after a backslash ends the statement. Without it, the
        # next line would become part of that statement.
        ends_continuation = (
            number > 1
            and lines[number - 2].text.endswith("\\\n")
            and number - 1 not in commented
        )
        if line.text.strip() or number in protected or ends_continuation:
            kept.append(line)
    return kept


def _lines_inside_strings(tokens: list[tokenize.TokenInfo]) -> set[int]:
    inside: set[int] = set()
    open_strings = []  # Start lines of open f-strings and t-strings.
    for token in tokens:
        if token.type == tokenize.STRING:
            inside.update(range(token.start[0], token.end[0] + 1))
        elif token.type in STRING_STARTS:
            open_strings.append(token.start[0])
        elif token.type in STRING_ENDS:
            inside.update(range(open_strings.pop(), token.end[0] + 1))
    return inside


def _check_result(
    cleaned: str, expected: ast.Module, original_tokens: list[tokenize.TokenInfo]
) -> None:
    try:
        actual = parse_source(cleaned)
    except SourceError as error:
        raise CleaningError(f"cleaning produced invalid code: {error}") from error
    try:
        code_changed = ast.dump(actual) != ast.dump(expected)
    except RecursionError as error:
        raise CleaningError("code is too deeply nested to check") from error
    if code_changed:
        raise CleaningError("cleaning changed the code")
    if _comments(_tokenize(cleaned)) != _comments(original_tokens):
        raise CleaningError("cleaning changed the comments")


def _comments(tokens: list[tokenize.TokenInfo]) -> list[str]:
    return [token.string for token in tokens if token.type == tokenize.COMMENT]


def _tokenize(text: str) -> list[tokenize.TokenInfo]:
    """Return the tokens, without those that only describe layout."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (SyntaxError, tokenize.TokenError) as error:
        raise SourceError(f"cannot tokenize file: {error}") from error
    return [token for token in tokens if token.type not in LAYOUT_TOKENS]
