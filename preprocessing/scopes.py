"""Find the names that code uses and the scope each one is defined in.

Comparing names alone is not enough. If a file imports `json` but a function
has its own variable called `json`, that function is not using the import.
"""

import ast
import builtins
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import IntEnum

from preprocessing.source import SourceError, parse_source

type FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef
type ComponentNode = ast.ClassDef | FunctionNode

# Available without being defined. Python sets the dunder names itself, and
# WindowsError is only a built-in on Windows.
IMPLICIT_NAMES = set(dir(builtins)) | {
    "__class__",
    "__file__",
    "__module__",
    "__path__",
    "__qualname__",
    "WindowsError",
}


class Binding(IntEnum):
    """How a scope defines a name. If it does so twice, the highest value wins.

    For example, a name that is imported in `try` and set to None in `except`
    counts as an import.
    """

    VARIABLE = 1
    COMPONENT = 2
    IMPORT = 3
    RECEIVER = 4  # The `self` or `cls` parameter of a method.
    GLOBAL = 5  # Declared with `global`, so defined by the module.


@dataclass(frozen=True)
class Scope:
    id: str | None  # A component ID, or None for the module.
    names: dict[str, Binding]
    is_class: bool = False
    is_type_parameters: bool = False


type Scopes = tuple[Scope, ...]  # From the module inwards.


@dataclass(frozen=True)
class NameUse:
    name: str
    scope_id: str | None
    is_call: bool
    line: int


def find_scope(name: str, scopes: Scopes) -> Scope | None:
    """Return the scope that defines `name`, or None if none of them do."""
    # Functions inside a class cannot see names from the class body, but the
    # annotations of a generic method can.
    class_is_visible = True
    for scope in reversed(scopes):
        if scope.is_class and not class_is_visible:
            continue
        if not scope.is_type_parameters:
            class_is_visible = False
        binding = scope.names.get(name)
        if binding == Binding.GLOBAL:
            return scopes[0] if name in scopes[0].names else None
        if binding is not None:
            return scope
    return None


def is_local_variable(name: str, scopes: Scopes) -> bool:
    """Check whether `name` is a variable or parameter, rather than a module's."""
    scope = find_scope(name, scopes)
    return (
        scope is not None
        and scope is not scopes[0]
        and scope.names[name] in (Binding.VARIABLE, Binding.RECEIVER)
    )


def dotted_name(node: ast.AST | None) -> str | None:
    """Return names such as "a.b.c" or "super().method", or None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    elif (
        parts
        and isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "super"
    ):
        parts.append("super()")
    else:
        return None
    return ".".join(reversed(parts))


def import_local_name(statement: ast.Import | ast.ImportFrom, alias: ast.alias) -> str:
    """Return the name an import defines. `import a.b` defines "a"."""
    if alias.asname:
        return alias.asname
    if isinstance(statement, ast.Import):
        return alias.name.partition(".")[0]
    return alias.name


def all_parameters(arguments: ast.arguments) -> list[ast.arg]:
    parameters = [*arguments.posonlyargs, *arguments.args]
    if arguments.vararg:
        parameters.append(arguments.vararg)
    parameters.extend(arguments.kwonlyargs)
    if arguments.kwarg:
        parameters.append(arguments.kwarg)
    return parameters


def walk_scope(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Walk nodes in source order without entering functions, classes or lambdas.

    Those are still returned, but what is inside them is not.
    """
    pending = list(nodes)[::-1]
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(
            node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda
        ):
            pending.extend(list(ast.iter_child_nodes(node))[::-1])


def module_scope(tree: ast.Module) -> Scope:
    return Scope(None, _bound_names(tree.body))


def class_scope(node: ast.ClassDef, scope_id: str) -> Scope:
    return Scope(scope_id, _bound_names(node.body), is_class=True)


def function_scope(node: FunctionNode, scope_id: str, receiver: str | None) -> Scope:
    names = _bound_names(node.body)
    for parameter in all_parameters(node.args):
        names.setdefault(parameter.arg, Binding.VARIABLE)
    if receiver is not None:
        names[receiver] = Binding.RECEIVER
    return Scope(scope_id, names)


def type_parameter_scope(node: ComponentNode | ast.TypeAlias) -> Scope:
    """Return the scope of names such as T in `def first[T](items: list[T])`."""
    names = {parameter.name: Binding.VARIABLE for parameter in node.type_params}
    return Scope(None, names, is_type_parameters=True)


def find_names(
    node: ast.Module | ComponentNode, outer: Scopes, inner: Scopes
) -> list[NameUse]:
    """Return the names `node` uses, leaving out the components inside it.

    Decorators, parameters, annotations and bases are looked up in `outer`, and
    the body in `inner`.
    """
    header = _NameFinder(outer)
    if not isinstance(node, ast.Module):
        header.visit_header(node)
    body = _NameFinder(inner, header.found)
    for statement in node.body:
        body.visit(statement)
    return list(body.found.values())


def _variables(names: Iterable[str]) -> Scope:
    return Scope(None, dict.fromkeys(names, Binding.VARIABLE))


def _bound_names(body: list[ast.stmt]) -> dict[str, Binding]:
    """Return the names assigned, imported or otherwise defined in a scope."""
    names: dict[str, Binding] = {}
    nonlocals: set[str] = set()
    comprehension_targets: set[ast.AST] = set()

    def bind(name: str | None, binding: Binding) -> None:
        if name is not None:
            names[name] = max(binding, names.get(name, binding))

    for node in walk_scope(body):
        match node:
            case ast.comprehension():
                # `x` in `[x for x in items]` only exists in the comprehension.
                comprehension_targets.update(ast.walk(node.target))
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                if node not in comprehension_targets:
                    bind(name, Binding.VARIABLE)
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                bind(node.name, Binding.COMPONENT)
            case ast.Import() | ast.ImportFrom():
                for alias in node.names:
                    if alias.name != "*":
                        bind(import_local_name(node, alias), Binding.IMPORT)
            case ast.ExceptHandler() | ast.MatchAs() | ast.MatchStar():
                bind(node.name, Binding.VARIABLE)
            case ast.MatchMapping():
                bind(node.rest, Binding.VARIABLE)
            case ast.Global():
                for name in node.names:
                    bind(name, Binding.GLOBAL)
            case ast.Nonlocal():
                nonlocals.update(node.names)

    return {name: kind for name, kind in names.items() if name not in nonlocals}


class _NameFinder(ast.NodeVisitor):
    def __init__(
        self,
        scopes: Scopes,
        found: dict[tuple[str, str | None, bool], NameUse] | None = None,
    ) -> None:
        self.scopes = scopes
        self.found = {} if found is None else found

    def visit_header(self, node: ComponentNode) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._visit_type_parameters(node)
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                self._visit_annotation(base)
            for keyword in node.keywords:
                self.visit(keyword)
            return
        for parameter in all_parameters(node.args):
            self._visit_annotation(parameter.annotation)
        self._visit_defaults(node.args)
        self._visit_annotation(node.returns)

    # Components inside this one are handled separately.
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        pass

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        pass

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self._add(node.id, node.lineno, is_call=False)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        name = dotted_name(node)
        # Assigning to `a.b` uses `a`, but not `a.b`.
        if name is None or not isinstance(node.ctx, ast.Load):
            self.generic_visit(node)
        else:
            self._add(name, node.lineno, is_call=False)
            self._visit_super_arguments(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = dotted_name(node.func)
        if name is None:
            self.visit(node.func)
        else:
            self._add(name, node.lineno, is_call=True)
            self._visit_super_arguments(node.func)
        for argument in [*node.args, *node.keywords]:
            self.visit(argument)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        # Unlike a normal assignment, `a.b += 1` also reads the old value.
        name = dotted_name(node.target)
        if name is None:
            self.visit(node.target)
        else:
            self._add(name, node.lineno, is_call=False)
            self._visit_super_arguments(node.target)
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self._visit_annotation(node.annotation)
        if node.value is not None:
            self.visit(node.value)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        with self._inside(type_parameter_scope(node)):
            self._visit_type_parameters(node)
            self._visit_annotation(node.value)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._visit_defaults(node.args)
        with self._inside(_variables(p.arg for p in all_parameters(node.args))):
            self.visit(node.body)

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, [node.elt])

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, [node.key, node.value])

    def _visit_super_arguments(self, node: ast.expr) -> None:
        """Visit the arguments in `super(Child, self).method`."""
        while isinstance(node, ast.Attribute):
            node = node.value
        if isinstance(node, ast.Call):
            for argument in node.args:
                self.visit(argument)

    def _visit_comprehension(
        self, generators: list[ast.comprehension], results: list[ast.expr]
    ) -> None:
        # Python evaluates the first iterable outside the comprehension.
        self.visit(generators[0].iter)
        targets = _variables(
            node.id
            for generator in generators
            for node in ast.walk(generator.target)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        )
        with self._inside(targets):
            for index, generator in enumerate(generators):
                if index > 0:
                    self.visit(generator.iter)
                for node in [generator.target, *generator.ifs]:
                    self.visit(node)
            for node in results:
                self.visit(node)

    def _visit_defaults(self, arguments: ast.arguments) -> None:
        for default in [*arguments.defaults, *arguments.kw_defaults]:
            if default is not None:  # None marks a required keyword parameter.
                self.visit(default)

    def _visit_type_parameters(self, node: ComponentNode | ast.TypeAlias) -> None:
        for parameter in node.type_params:
            self._visit_annotation(getattr(parameter, "bound", None))
            self._visit_annotation(parameter.default_value)

    def _visit_annotation(self, node: ast.expr | None) -> None:
        """Visit a type, including types written as strings like "Signer"."""
        match node:
            case None:
                pass
            case ast.Constant(value=str(text)):
                expression = _parse_string_annotation(text, node.lineno)
                if expression is not None:
                    self._visit_annotation(expression)
            case ast.Subscript():
                self.visit(node.value)
                kind = (dotted_name(node.value) or "").rpartition(".")[2]
                if kind == "Literal":
                    return  # Strings in Literal["a"] are values, not types.
                if kind == "Annotated" and isinstance(node.slice, ast.Tuple):
                    # Only the first item is a type. The rest can be anything.
                    self._visit_annotation(node.slice.elts[0])
                    for item in node.slice.elts[1:]:
                        self.visit(item)
                    return
                self._visit_annotation(node.slice)
            case ast.BinOp():
                self._visit_annotation(node.left)
                self._visit_annotation(node.right)
            case ast.Tuple() | ast.List():
                for item in node.elts:
                    self._visit_annotation(item)
            case _:
                self.visit(node)

    @contextmanager
    def _inside(self, scope: Scope) -> Iterator[None]:
        outer = self.scopes
        self.scopes = (*outer, scope)
        try:
            yield
        finally:
            self.scopes = outer

    def _add(self, name: str, line: int, is_call: bool) -> None:
        first, _, rest = name.partition(".")
        scope = find_scope(first, self.scopes)
        scope_id = None
        if scope is None:
            # A name that is not defined here may come from a star import.
            if first in IMPLICIT_NAMES:
                return
        elif scope is not self.scopes[0]:
            binding = scope.names[first]
            if binding == Binding.VARIABLE:
                return
            if binding == Binding.RECEIVER and not rest:
                return  # `self` alone says nothing, unlike `self.sign`.
            scope_id = scope.id
        key = (name, scope_id, is_call)
        self.found.setdefault(key, NameUse(name, scope_id, is_call, line))


def _parse_string_annotation(text: str, line: int) -> ast.expr | None:
    try:
        # Parentheses allow the annotation to span several lines.
        body = parse_source(f"({text})").body
    except SourceError:
        return None
    if len(body) != 1 or not isinstance(body[0], ast.Expr):
        return None
    expression = body[0].value
    for node in ast.walk(expression):
        if hasattr(node, "lineno"):
            node.lineno = line
    return expression
