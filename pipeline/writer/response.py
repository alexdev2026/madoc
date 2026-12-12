"""Get the docstring out of the writer model's response."""

import ast
import inspect
import re

# The whole response in a code block, with or without a language name.
CODE_BLOCK = re.compile(r"```[a-zA-Z]*\n(.*?)\n?```", re.DOTALL)
# The start of a class or function, after any decorators. The rest of the code
# may not be valid.
DEFINITION = re.compile(
    r"(?:@[\w.]+(?:\(.*\))?\s*\n\s*)*"
    r"(?:(?:async\s+)?def\s+\w+\s*[\[(]|class\s+\w+\s*(?:[\[(].*[\])]\s*)?:)"
)
QUOTED = re.compile(r'[rRuU]?("""|\'\'\')(.*)\1', re.DOTALL)


class ResponseError(Exception):
    """The response does not contain a docstring that can be used."""


def extract_docstring(response: str) -> str:
    """Return the docstring text in a response, with normal indentation.

    A code block or quotes around the whole docstring are removed, because they
    do not change what it says. Nothing else is fixed, so that the evaluation
    still sees the model's other mistakes.
    """
    text = response.strip()
    if block := CODE_BLOCK.fullmatch(text):
        text = block[1].strip()
    if DEFINITION.match(text) or _has_definition(text):
        raise ResponseError("the response contains code instead of a docstring")
    if quoted := QUOTED.fullmatch(text):
        text = quoted[2]
    text = inspect.cleandoc(text).strip()
    if not text:
        raise ResponseError("the response is empty")
    return text


def _has_definition(text: str) -> bool:
    """Check whether the text is Python code that defines something.

    A docstring can include code as an example, but is not valid code itself.
    """
    try:
        body = ast.parse(text).body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return any(
        isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        for node in body
    )


def read_response(text: str, finish_reason: str) -> tuple[str | None, str | None]:
    """Return the docstring in a response, or the reason it cannot be used.

    The baselines and MADoc's writer both use this, so their results are read
    in exactly the same way.
    """
    if finish_reason != "stop":
        # It may have been cut off in the middle, so it is not used.
        return None, f"the response did not finish: {finish_reason}"
    try:
        return extract_docstring(text), None
    except ResponseError as error:
        return None, str(error)
