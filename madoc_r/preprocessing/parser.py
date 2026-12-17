"""Extract metadata from one Python file.

Only the file itself is used. Working out which files its imports refer to
needs the whole repository, so that is left to the import resolver.
"""

import ast
from bisect import bisect_right
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import chain, count

from preprocessing.cleaner import CleanedSource
from preprocessing.discovery import SourceFile
from preprocessing.metadata import (
    Base,
    ClassComponent,
    Component,
    ComponentKind,
    FileMetadata,
    FunctionComponent,
    Import,
    Lines,
    MethodType,
    Parameter,
    ParameterKind,
    RaisedException,
    Reference,
    Variable,
)
from preprocessing.scopes import (
    ComponentNode,
    FunctionNode,
    Scopes,
    class_scope,
    dotted_name,
    find_names,
    function_scope,
    import_local_name,
    is_local_variable,
    module_scope,
    type_parameter_scope,
    walk_scope,
)
from preprocessing.source import SourceError, normalize_newlines, parse_source

MAX_VALUE_LENGTH = 500
PROPERTY_ACCESSORS = {"getter", "setter", "deleter"}
# Python treats these as class or static methods without a decorator, and
# passes the class as their first argument.
IMPLICIT_CLASS_METHODS = {"__new__", "__init_subclass__", "__class_getitem__"}


def parse_file(file: SourceFile, text: str, cleaned: CleanedSource) -> FileMetadata:
    """Extract metadata from `text`, the original source of `file`.

    `cleaned` must be the result of cleaning the same text. It provides the
    docstrings and the cleaned line numbers.
    """
    try:
        return _FileParser(file, normalize_newlines(text), cleaned).parse()
    except RecursionError as error:
        raise SourceError("code is too deeply nested to parse") from error


@dataclass(frozen=True)
class _Context:
    """Where a statement is."""

    parent: Component | None
    scopes: Scopes
    type_checking_only: bool = False
    in_try: bool = False
    in_condition: bool = False


@dataclass(frozen=True)
class _Assignment:
    target: ast.Name | ast.Attribute
    annotation: ast.expr | None
    value: ast.expr | None
    node: ast.AST  # The code to record the line numbers of.


class _FileParser:
    def __init__(self, file: SourceFile, text: str, cleaned: CleanedSource) -> None:
        self.file = file
        self.text = text
        self.cleaned = cleaned
        self.docstrings = {item.owner_line: item for item in cleaned.docstrings}
        self.imports: list[Import] = []
        self.components: list[ClassComponent | FunctionComponent] = []
        self.component_ids: set[str] = set()

    def parse(self) -> FileMetadata:
        tree = parse_source(self.text)
        scopes = (module_scope(tree),)
        self._visit_all(tree.body, _Context(parent=None, scopes=scopes))

        file = self.file
        docstring = self.docstrings.get(0)
        exports, exports_complete = _find_exports(tree)
        return FileMetadata(
            file_id=file.file_id,
            repository_id=file.repository_id,
            path=file.relative_path.as_posix(),
            role=file.role,
            is_package=file.is_package,
            module_name=file.module_name,
            source_root=file.source_root and file.source_root.as_posix(),
            original_line_count=_count_lines(self.text),
            cleaned_line_count=len(self.cleaned.line_map),
            cleaned_character_count=len(self.cleaned.text),
            docstring=docstring.text if docstring else None,
            placeholder_added=docstring.placeholder_added if docstring else False,
            exports=exports,
            exports_complete=exports_complete,
            imports=self.imports,
            variables=self._variables(_assignments(tree.body), defined_in=None),
            components=self.components,
            references=self._references(tree, scopes, scopes),
        )

    def _visit_all(self, nodes: Iterable[ast.AST], context: _Context) -> None:
        for node in nodes:
            self._visit(node, context)

    def _visit(self, node: ast.AST, context: _Context) -> None:
        match node:
            case ast.ClassDef():
                self._add_class(node, context)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                self._add_function(node, context)
            case ast.Import() | ast.ImportFrom():
                self._add_imports(node, context)
            case ast.If():
                self._visit_if(node, context)
            case ast.Try() | ast.TryStar():
                inside = replace(context, in_try=True)
                self._visit_all([*node.body, *node.handlers, *node.orelse], inside)
                self._visit_all(node.finalbody, context)
            case ast.Match():
                self._visit_all(node.cases, replace(context, in_condition=True))
            case _:
                self._visit_all(_child_statements(node), context)

    def _visit_if(self, node: ast.If, context: _Context) -> None:
        type_checking = replace(context, type_checking_only=True)
        condition = replace(context, in_condition=True)
        if _is_type_checking(node.test):
            body, orelse = type_checking, context
        elif (
            isinstance(node.test, ast.UnaryOp)
            and isinstance(node.test.op, ast.Not)
            and _is_type_checking(node.test.operand)
        ):
            body, orelse = context, type_checking
        else:
            body = orelse = condition
        self._visit_all(node.body, body)
        self._visit_all(node.orelse, orelse)

    def _add_imports(
        self, node: ast.Import | ast.ImportFrom, context: _Context
    ) -> None:
        for alias in node.names:
            if isinstance(node, ast.ImportFrom):
                module, name, level = node.module or "", alias.name, node.level
            else:
                module, name, level = alias.name, None, 0
            self.imports.append(
                Import(
                    module=module,
                    name=name,
                    alias=alias.asname,
                    level=level,
                    local_name=None if name == "*" else import_local_name(node, alias),
                    scope_id=_id(context.parent),
                    type_checking_only=context.type_checking_only,
                    in_try=context.in_try,
                    in_condition=context.in_condition,
                    lines=self._lines(node),
                )
            )

    def _add_class(self, node: ast.ClassDef, context: _Context) -> None:
        component_id = self._new_id(node, context.parent)
        outer = _add_type_parameters(node, context.scopes)
        inner = (*outer, class_scope(node, component_id))
        component = ClassComponent(
            **self._common_fields(node, context, component_id, outer, inner),
            kind=ComponentKind.CLASS,
            signature=_class_signature(node),
            bases=[
                Base(expression=ast.unparse(base), name=_base_name(base))
                for base in node.bases
            ],
            keywords={
                keyword.arg or "**": ast.unparse(keyword.value)
                for keyword in node.keywords
            },
            class_attributes=self._variables(_assignments(node.body), component_id),
        )
        self.components.append(component)
        self._visit_all(
            node.body, replace(context, parent=component, scopes=inner)
        )

    def _add_function(self, node: FunctionNode, context: _Context) -> None:
        parent = context.parent
        method_type = (
            _method_type(node) if isinstance(parent, ClassComponent) else None
        )
        receiver = _receiver(node, method_type)
        component_id = self._new_id(node, parent)
        outer = _add_type_parameters(node, context.scopes)
        inner = (*outer, function_scope(node, component_id, receiver))
        own_nodes = list(walk_scope(node.body))
        component = FunctionComponent(
            **self._common_fields(node, context, component_id, outer, inner),
            kind=ComponentKind.METHOD if method_type else ComponentKind.FUNCTION,
            signature=_function_signature(node),
            is_async=isinstance(node, ast.AsyncFunctionDef),
            is_overload=_is_overload(node),
            method_type=method_type,
            parameters=_parameters(node.args, receiver),
            return_annotation=_unparse(node.returns),
            returns_value=any(_returns_value(item) for item in own_nodes),
            yields=any(isinstance(n, ast.Yield | ast.YieldFrom) for n in own_nodes),
            raises=self._raises(node.body, inner),
        )
        self.components.append(component)
        if receiver is not None and isinstance(parent, ClassComponent):
            self._add_receiver_attributes(node, parent, component, receiver)
        # Code in a function does not run as part of the `try` or `if` around it.
        self._visit_all(
            node.body,
            replace(
                context,
                parent=component,
                scopes=inner,
                in_try=False,
                in_condition=False,
            ),
        )

    def _add_receiver_attributes(
        self,
        node: FunctionNode,
        parent: ClassComponent,
        method: FunctionComponent,
        receiver: str,
    ) -> None:
        """Record assignments such as `self.name = value`."""
        if method.method_type == MethodType.CLASS:
            attributes = parent.class_attributes
        else:
            attributes = parent.instance_attributes
        known = {attribute.name for attribute in attributes}
        found = self._variables(
            _assignments(node.body), method.component_id, receiver=receiver
        )
        attributes.extend(item for item in found if item.name not in known)

    def _common_fields(
        self,
        node: ComponentNode,
        context: _Context,
        component_id: str,
        outer: Scopes,
        inner: Scopes,
    ) -> dict:
        parent = context.parent
        docstring = self.docstrings.get(node.lineno)
        return {
            "component_id": component_id,
            "name": node.name,
            "qualified_name": (
                f"{parent.qualified_name}.{node.name}" if parent else node.name
            ),
            "parent_id": _id(parent),
            "decorators": [ast.unparse(item) for item in node.decorator_list],
            "docstring": docstring.text if docstring else None,
            "placeholder_added": docstring.placeholder_added if docstring else False,
            "lines": self._lines(node),
            "references": self._references(node, outer, inner),
        }

    def _new_id(self, node: ComponentNode, parent: Component | None) -> str:
        """Create an ID that is unique even if the name is repeated.

        Overloads end in "@overload1", "@overload2" and so on, which leaves the
        plain ID for the implementation. Property accessors end in their type,
        such as "@setter". Any other repeats end in "@2", "@3" and so on.
        """
        prefix = f"{parent.component_id}." if parent else f"{self.file.file_id}::"
        base = prefix + node.name
        if _is_overload(node):
            candidates = (f"{base}@overload{number}" for number in count(1))
        else:
            accessor = _property_accessor(node)
            if accessor:
                base = f"{base}@{accessor}"
            candidates = chain([base], (f"{base}@{number}" for number in count(2)))

        new_id = next(item for item in candidates if item not in self.component_ids)
        self.component_ids.add(new_id)
        return new_id

    def _references(
        self, node: ast.Module | ComponentNode, outer: Scopes, inner: Scopes
    ) -> list[Reference]:
        return [
            Reference(
                name=use.name,
                scope_id=use.scope_id,
                is_call=use.is_call,
                original_line=use.line,
                cleaned_line=self._cleaned_line(use.line),
            )
            for use in find_names(node, outer, inner)
        ]

    def _variables(
        self,
        assignments: Iterable[_Assignment],
        defined_in: str | None,
        receiver: str | None = None,
    ) -> list[Variable]:
        """Return the first assignment of each plain name.

        With a receiver such as "self", return its attributes instead.
        """
        variables: dict[str, Variable] = {}
        for assignment in assignments:
            match assignment.target:
                case ast.Name(id=name) if receiver is None:
                    pass
                case ast.Attribute(attr=name, value=ast.Name(id=owner)) if (
                    owner == receiver
                ):
                    pass
                case _:
                    continue
            if name not in variables:
                variables[name] = Variable(
                    name=name,
                    annotation=_unparse(assignment.annotation),
                    value=_shorten(_unparse(assignment.value)),
                    defined_in=defined_in,
                    lines=self._lines(assignment.node),
                )
        return list(variables.values())

    def _raises(self, body: list[ast.stmt], scopes: Scopes) -> list[RaisedException]:
        return [
            RaisedException(
                exception=exception,
                expression=_unparse(node.exc),
                is_reraise=is_reraise,
                original_line=node.lineno,
                cleaned_line=self._cleaned_line(node.lineno),
            )
            for node, handlers in _find_raises(body, ())
            for exception, is_reraise in _raised_types(node, handlers, scopes)
        ]

    def _lines(self, node: ast.AST) -> Lines:
        # The line of a decorated class or function is its `class` or `def`.
        decorators = getattr(node, "decorator_list", [])
        start = min([node.lineno, *(item.lineno for item in decorators)])
        return Lines(
            original_start=start,
            original_end=node.end_lineno,
            cleaned_start=self._cleaned_line(start),
            cleaned_end=self._cleaned_line(node.end_lineno),
        )

    def _cleaned_line(self, original_line: int) -> int:
        """Return the matching cleaned line, or the one before if it was removed.

        Only the last line of a component can have been removed, when its body
        was just a docstring. The line before it is then the `pass`.
        """
        return bisect_right(self.cleaned.line_map, original_line)


def _id(component: Component | None) -> str | None:
    return component.component_id if component else None


def _unparse(node: ast.AST | None) -> str | None:
    return None if node is None else ast.unparse(node)


def _shorten(value: str | None) -> str | None:
    if value is None or len(value) <= MAX_VALUE_LENGTH:
        return value
    return value[: MAX_VALUE_LENGTH - 3] + "..."


def _count_lines(text: str) -> int:
    return text.count("\n") + (not text.endswith("\n") and text != "")


def _last_part(node: ast.AST) -> str:
    """Return "overload" for both `overload` and `typing.overload`."""
    return (dotted_name(node) or "").rpartition(".")[2]


def _child_statements(node: ast.AST) -> Iterator[ast.AST]:
    """Return the statements directly inside another statement."""
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.stmt | ast.ExceptHandler | ast.match_case):
            yield child


def _add_type_parameters(node: ComponentNode, scopes: Scopes) -> Scopes:
    return (*scopes, type_parameter_scope(node)) if node.type_params else scopes


def _is_type_checking(test: ast.expr) -> bool:
    return _last_part(test) == "TYPE_CHECKING"


def _is_overload(node: ComponentNode) -> bool:
    return any(_last_part(item) == "overload" for item in node.decorator_list)


def _property_accessor(node: ComponentNode) -> str | None:
    """Return "setter" for `@name.setter`, and similarly for the others."""
    for decorator in node.decorator_list:
        if (
            isinstance(decorator, ast.Attribute)
            and decorator.attr in PROPERTY_ACCESSORS
            and _last_part(decorator.value) == node.name
        ):
            return decorator.attr
    return None


def _method_type(node: FunctionNode) -> MethodType:
    if node.name in IMPLICIT_CLASS_METHODS:
        return MethodType.CLASS
    decorators = {_last_part(item) for item in node.decorator_list}
    if "staticmethod" in decorators:
        return MethodType.STATIC
    if "classmethod" in decorators:
        return MethodType.CLASS
    return MethodType.INSTANCE


def _receiver(node: FunctionNode, method_type: MethodType | None) -> str | None:
    """Return the name of a method's `self` or `cls` parameter, if it has one."""
    if method_type in (None, MethodType.STATIC):
        return None
    positional = [*node.args.posonlyargs, *node.args.args]
    return positional[0].arg if positional else None


def _parameters(arguments: ast.arguments, receiver: str | None) -> list[Parameter]:
    def parameter(
        node: ast.arg, kind: ParameterKind, default: ast.expr | None = None
    ) -> Parameter:
        return Parameter(
            name=node.arg,
            kind=kind,
            annotation=_unparse(node.annotation),
            default=_unparse(default),
            is_receiver=node.arg == receiver,
        )

    positional = [
        *((node, ParameterKind.POSITIONAL_ONLY) for node in arguments.posonlyargs),
        *((node, ParameterKind.POSITIONAL_OR_KEYWORD) for node in arguments.args),
    ]
    # Defaults belong to the last positional parameters.
    required = len(positional) - len(arguments.defaults)
    defaults = [None] * required + arguments.defaults

    parameters = [
        parameter(node, kind, default)
        for (node, kind), default in zip(positional, defaults, strict=True)
    ]
    if arguments.vararg:
        parameters.append(parameter(arguments.vararg, ParameterKind.VAR_POSITIONAL))
    for node, default in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True):
        parameters.append(parameter(node, ParameterKind.KEYWORD_ONLY, default))
    if arguments.kwarg:
        parameters.append(parameter(arguments.kwarg, ParameterKind.VAR_KEYWORD))
    return parameters


def _function_signature(node: FunctionNode) -> str:
    keyword = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    returns = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    parameters = ast.unparse(node.args)
    return f"{keyword} {node.name}{_type_parameters(node)}({parameters}){returns}"


def _class_signature(node: ast.ClassDef) -> str:
    arguments = [ast.unparse(item) for item in [*node.bases, *node.keywords]]
    parentheses = f"({', '.join(arguments)})" if arguments else ""
    return f"class {node.name}{_type_parameters(node)}{parentheses}"


def _type_parameters(node: ComponentNode) -> str:
    if not node.type_params:
        return ""
    return f"[{', '.join(ast.unparse(item) for item in node.type_params)}]"


def _base_name(base: ast.expr) -> str | None:
    """Return "Serializer" for both `Serializer` and `Serializer[str]`."""
    return dotted_name(base.value if isinstance(base, ast.Subscript) else base)


def _returns_value(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Return)
        and node.value is not None
        and not (isinstance(node.value, ast.Constant) and node.value.value is None)
    )


def _assignments(body: list[ast.stmt]) -> Iterator[_Assignment]:
    """Find assignments, leaving out those in nested functions and classes."""
    for node in walk_scope(body):
        match node:
            case ast.Assign():
                for target in node.targets:
                    yield from _unpack_target(target, node.value, node)
            case ast.AnnAssign(target=ast.Name() | ast.Attribute()):
                yield _Assignment(node.target, node.annotation, node.value, node)
            case ast.TypeAlias():
                yield _Assignment(node.name, None, node.value, node)
            case ast.withitem(optional_vars=ast.expr()):
                yield from _unpack_target(node.optional_vars, None, node.optional_vars)


def _unpack_target(
    target: ast.expr, value: ast.expr | None, node: ast.AST
) -> Iterator[_Assignment]:
    match target:
        case ast.Name() | ast.Attribute():
            yield _Assignment(target, None, value, node)
        case ast.Starred():
            yield from _unpack_target(target.value, None, node)
        case ast.Tuple() | ast.List():
            # Which part of the value each name gets may not be known.
            for item in target.elts:
                yield from _unpack_target(item, None, node)


def _find_raises(
    nodes: Iterable[ast.AST], handlers: tuple[ast.ExceptHandler, ...]
) -> Iterator[tuple[ast.Raise, tuple[ast.ExceptHandler, ...]]]:
    """Find `raise` statements and the `except` blocks around each one."""
    for node in nodes:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            continue
        if isinstance(node, ast.Raise):
            yield node, handlers
            continue
        inside = handlers
        if isinstance(node, ast.ExceptHandler):
            inside = (*handlers, node)
        yield from _find_raises(_child_statements(node), inside)


def _raised_types(
    node: ast.Raise, handlers: tuple[ast.ExceptHandler, ...], scopes: Scopes
) -> list[tuple[str | None, bool]]:
    """Return each exception type that could be raised, and if it is a re-raise."""
    if node.exc is None:
        return [(name, True) for name in _caught_types(handlers[-1:])]

    if isinstance(node.exc, ast.Name):
        for handler in reversed(handlers):
            if handler.name == node.exc.id:
                return [(name, True) for name in _caught_types((handler,))]

    target = node.exc
    if isinstance(target, ast.Call):
        if _last_part(target.func) == "cast" and len(target.args) == 2:
            target = target.args[0]  # cast(ValueError, error)
        else:
            target = target.func  # ValueError("message")

    name = dotted_name(target)
    if name is None or is_local_variable(name.partition(".")[0], scopes):
        return [(None, False)]
    return [(name, False)]


def _caught_types(handlers: tuple[ast.ExceptHandler, ...]) -> list[str | None]:
    if not handlers:
        return [None]
    caught = handlers[0].type
    if isinstance(caught, ast.Tuple):
        return [dotted_name(item) for item in caught.elts]
    return [dotted_name(caught)]


def _find_exports(tree: ast.Module) -> tuple[list[str] | None, bool]:
    """Read `__all__`, and report whether all of it could be read."""
    exports: list[str] | None = None
    complete = True

    for node in walk_scope(tree.body):
        replaces = False
        match node:
            case ast.Assign(targets=targets, value=value) if any(
                _is_all(target) for target in targets
            ):
                replaces = True
            case ast.AnnAssign(target=target, value=ast.expr() as value) if _is_all(
                target
            ):
                replaces = True
            case ast.AugAssign(target=target, op=ast.Add(), value=value) if _is_all(
                target
            ):
                pass
            case ast.Call(
                func=ast.Attribute(value=owner, attr="extend"), args=[value]
            ) if _is_all(owner):
                pass
            case ast.Call(
                func=ast.Attribute(value=owner, attr="append"), args=[item]
            ) if _is_all(owner):
                value = ast.List(elts=[item])
            case ast.Call(func=ast.Attribute(value=owner)) if _is_all(owner):
                complete = False  # Another change, such as __all__.remove(name).
                continue
            case _:
                continue

        names, names_complete = _read_names(value)
        if replaces and exports is not None:
            # With several definitions, as in if/else, keep the names from all
            # of them, since it is not clear which one is used.
            complete = False
        exports = list(dict.fromkeys([*(exports or []), *names]))
        complete = complete and names_complete
    return exports, complete


def _is_all(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == "__all__"


def _read_names(node: ast.expr) -> tuple[list[str], bool]:
    """Read the strings in a list, and report whether all of it could be read."""
    match node:
        case ast.List(elts=items) | ast.Tuple(elts=items):
            names = [
                item.value
                for item in items
                if isinstance(item, ast.Constant) and isinstance(item.value, str)
            ]
            return names, len(names) == len(items)
        case ast.BinOp(left=left, op=ast.Add(), right=right):
            left_names, left_complete = _read_names(left)
            right_names, right_complete = _read_names(right)
            return left_names + right_names, left_complete and right_complete
        case _:
            return [], False
