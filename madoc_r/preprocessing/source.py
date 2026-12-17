"""Read, parse and encode Python source. Shared by the cleaner and the parser."""

import ast
import io
import tokenize
import warnings
from dataclasses import dataclass
from pathlib import Path


class SourceError(Exception):
    """Python source could not be read, parsed or processed."""


@dataclass(frozen=True)
class SourceText:
    text: str  # Line endings are always "\n".
    encoding: str


def read_source(path: Path) -> SourceText:
    """Read a Python file using the encoding it declares (UTF-8 by default)."""
    data = path.read_bytes()
    try:
        encoding = detect_encoding(data)
        text = data.decode(encoding)
    except (SyntaxError, UnicodeDecodeError) as error:
        raise SourceError(f"cannot decode file: {error}") from error
    return SourceText(normalize_newlines(text), encoding)


def detect_encoding(data: bytes) -> str:
    return tokenize.detect_encoding(io.BytesIO(data).readline)[0]


def normalize_newlines(text: str) -> str:
    """Use "\\n" for every line ending, as Python does before parsing."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def parse_source(text: str) -> ast.Module:
    """Parse source, hiding warnings about the repository's own code."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise SourceError(f"cannot parse file: {error}") from error
