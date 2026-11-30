"""The facts recorded about each Python file.

Everything here comes directly from the source. Types, defaults, values and
decorators are stored as code in text form.
"""

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any


class ComponentKind(StrEnum):
    CLASS = "class"
    FUNCTION = "function"  # Includes functions nested inside other functions.
    METHOD = "method"


class MethodType(StrEnum):
    INSTANCE = "instance"
    CLASS = "class"
    STATIC = "static"


class ParameterKind(StrEnum):
    POSITIONAL_ONLY = "positional_only"
    POSITIONAL_OR_KEYWORD = "positional_or_keyword"
    VAR_POSITIONAL = "var_positional"  # *args
    KEYWORD_ONLY = "keyword_only"
    VAR_KEYWORD = "var_keyword"  # **kwargs


@dataclass(kw_only=True)
class Lines:
    """First and last line of some code, in the original and cleaned files."""

    original_start: int
    original_end: int
    cleaned_start: int
    cleaned_end: int


@dataclass(kw_only=True)
class Import:
    """One imported name. `import a, b` is stored as two of these."""

    module: str  # Without leading dots. Empty for `from . import name`.
    name: str | None  # "*" for a star import, None for `import module`.
    alias: str | None
    level: int  # Number of leading dots, so 0 for an absolute import.
    # The name this import defines: "a" for `import a.b`, None for "*".
    local_name: str | None
    # The class or function the import is in, or None for the module.
    scope_id: str | None
    type_checking_only: bool  # Under `if TYPE_CHECKING:`.
    in_try: bool
    in_condition: bool  # In any other `if`, or in a `match`.
    lines: Lines


@dataclass(kw_only=True)
class Reference:
    """A name used by some code, such as "Signer" or "utils.clean".

    Local variables and built-in names are left out. Each name is listed once,
    at its first use, and separately if it is both called and used in other
    ways. `super()` calls are stored as "super().method".
    """

    name: str
    # Where the first part of the name is defined: a class or function ID, or
    # None for the module. With Import.scope_id and Import.local_name, this
    # shows whether the name was imported. If it is the first parameter of a
    # method (usually `self` or `cls`), this is the ID of that method.
    scope_id: str | None
    is_call: bool
    original_line: int
    cleaned_line: int


@dataclass(kw_only=True)
class Variable:
    """A module variable, class attribute or instance attribute.

    Each name is listed once, where it is first assigned.
    """

    name: str
    annotation: str | None
    value: str | None  # Shortened if long. None if there is no single value.
    defined_in: str | None  # Component ID, or None for the module.
    lines: Lines


@dataclass(kw_only=True)
class Parameter:
    name: str
    kind: ParameterKind
    annotation: str | None
    default: str | None  # None if there is no default, "None" if it is None.
    # True for the `self` or `cls` of a method, which docstrings leave out.
    is_receiver: bool


@dataclass(kw_only=True)
class RaisedException:
    # None if the exception's type is not clear from the code, as in
    # `raise error` where `error` is a variable.
    exception: str | None
    expression: str | None  # The code after `raise`. None for a bare `raise`.
    is_reraise: bool  # Raises an exception caught by an enclosing `except`.
    original_line: int
    cleaned_line: int


@dataclass(kw_only=True)
class Base:
    expression: str  # Such as "Serializer[str]".
    name: str | None  # Such as "Serializer". None if it is not a plain name.


@dataclass(kw_only=True)
class Component:
    """What classes, functions and methods have in common."""

    component_id: str  # Unique, even when several definitions share a name.
    name: str
    qualified_name: str  # Such as "Signer.sign".
    kind: ComponentKind
    parent_id: str | None  # The class or function this is defined in.
    signature: str
    decorators: list[str]
    docstring: str | None  # The original docstring, or None without one.
    # True if cleaning left a `pass` where the docstring was.
    placeholder_added: bool
    lines: Lines  # Includes decorators.
    # Names used by this component, but not by the components inside it.
    references: list[Reference]


@dataclass(kw_only=True)
class ClassComponent(Component):
    bases: list[Base]
    keywords: dict[str, str]  # Such as {"metaclass": "ABCMeta"}.
    class_attributes: list[Variable] = field(default_factory=list)
    instance_attributes: list[Variable] = field(default_factory=list)


@dataclass(kw_only=True)
class FunctionComponent(Component):
    is_async: bool
    is_overload: bool  # A typing stub marked with @overload.
    method_type: MethodType | None  # None unless this is a method.
    parameters: list[Parameter]
    return_annotation: str | None
    returns_value: bool  # Returns something other than None.
    yields: bool
    raises: list[RaisedException]


@dataclass(kw_only=True)
class FileMetadata:
    file_id: str
    repository_id: str
    path: str  # Relative to the repository.
    role: str
    is_package: bool
    module_name: str | None
    source_root: str | None
    original_line_count: int
    cleaned_line_count: int
    cleaned_character_count: int
    docstring: str | None
    placeholder_added: bool
    # The names in __all__, or None if it is not defined.
    exports: list[str] | None
    exports_complete: bool  # False if part of __all__ is worked out at runtime.
    imports: list[Import]
    variables: list[Variable]
    components: list[ClassComponent | FunctionComponent]  # In source order.
    references: list[Reference]  # Names used outside any component.

    def to_dict(self) -> dict[str, Any]:
        """Return the metadata in a form that can be saved as JSON."""
        return asdict(self)
