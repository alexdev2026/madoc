"""Compare a generated docstring with facts taken from the code.

Something is only scored if the code gives a clear answer. For the rest, the
result is None, or is left out of the counts.
"""

from dataclasses import dataclass

from evaluation.google_style import ParsedDocstring, parse_docstring
from preprocessing.metadata import ClassComponent, FunctionComponent

# Return types that mean a function returns nothing that needs documenting.
NO_VALUE = {None, "None", "NoReturn", "Never"}


@dataclass(frozen=True)
class Counts:
    """How many names are documented correctly, wrongly, or not at all."""

    correct: int = 0
    wrong: int = 0  # Documented, but not in the code.
    missing: int = 0  # In the code, but not documented.

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(
            self.correct + other.correct,
            self.wrong + other.wrong,
            self.missing + other.missing,
        )

    @property
    def precision(self) -> float | None:
        return _divide(self.correct, self.correct + self.wrong)

    @property
    def recall(self) -> float | None:
        return _divide(self.correct, self.correct + self.missing)

    @property
    def f1(self) -> float | None:
        return _divide(
            2 * self.correct, 2 * self.correct + self.wrong + self.missing
        )


@dataclass(frozen=True)
class StaticResult:
    problems: tuple[str, ...]  # Format problems.
    parameters: Counts | None  # None for classes.
    # The exceptions raised directly by the code. There is no count of wrong
    # ones, because a docstring can also list those from functions it calls.
    exceptions_found: int
    exceptions_expected: int
    # Whether "Returns" and "Yields" sections are only used when they should be.
    returns_correct: bool | None

    @property
    def is_google_style(self) -> bool:
        return not self.problems


def check_docstring(
    docstring: str, component: ClassComponent | FunctionComponent
) -> StaticResult:
    parsed = parse_docstring(docstring)
    if isinstance(component, ClassComponent):
        return StaticResult(tuple(parsed.problems), None, 0, 0, None)

    expected = _expected_exceptions(component)
    documented = {_last_part(name) for name in parsed.names_in("Raises")}
    return StaticResult(
        problems=tuple(parsed.problems),
        parameters=_check_parameters(parsed, component),
        exceptions_found=len(expected & documented),
        exceptions_expected=len(expected),
        returns_correct=_check_returns(parsed, component),
    )


def _check_parameters(
    parsed: ParsedDocstring, component: FunctionComponent
) -> Counts:
    expected = {item.name for item in component.parameters if not item.is_receiver}
    receivers = {item.name for item in component.parameters if item.is_receiver}
    # Both "args" and "*args" are fine for `*args`. Listing `self` is not asked
    # for, but is not a made-up parameter either.
    documented = {name.lstrip("*") for name in parsed.names_in("Args")} - receivers
    return Counts(
        correct=len(expected & documented),
        wrong=len(documented - expected),
        missing=len(expected - documented),
    )


def _expected_exceptions(component: FunctionComponent) -> set[str]:
    names = {
        _last_part(item.exception)
        for item in component.raises
        if item.exception is not None
    }
    # A lowercase name is a function that creates the exception, such as
    # `MyError.create()`, so the real type is not known.
    return {name for name in names if name.lstrip("_")[:1].isupper()}


def _check_returns(
    parsed: ParsedDocstring, component: FunctionComponent
) -> bool | None:
    has_returns = parsed.has_section("Returns")
    has_yields = parsed.has_section("Yields")
    if component.yields:
        # A generator can also return a value, but this is rarely documented.
        return has_yields if component.returns_value else has_yields and not has_returns
    if _is_property(component):
        # Google style describes a property like an attribute, so a "Returns"
        # section is not needed. It is not wrong either.
        return not has_yields
    if component.returns_value:
        return has_returns and not has_yields
    if component.return_annotation in NO_VALUE:
        return not has_returns and not has_yields
    return None  # Probably a stub, such as an abstract method.


def _is_property(component: FunctionComponent) -> bool:
    return any(
        _last_part(decorator) in ("property", "cached_property")
        for decorator in component.decorators
    )


def _last_part(name: str) -> str:
    return name.rpartition(".")[2]


def _divide(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None
