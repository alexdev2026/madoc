import json
from pathlib import Path, PurePosixPath
from textwrap import dedent

import pytest

from preprocessing.cleaner import clean_source
from preprocessing.discovery import FileRole, SourceFile
from preprocessing.metadata import ComponentKind, MethodType, ParameterKind
from preprocessing.parser import parse_file
from preprocessing.source import SourceError

FILE = SourceFile(
    file_id="demo::pkg/mod.py",
    repository_id="demo",
    path=Path("/demo/pkg/mod.py"),
    relative_path=PurePosixPath("pkg/mod.py"),
    role=FileRole.SOURCE,
    is_package=False,
    module_name="pkg.mod",
    source_root=PurePosixPath("."),
)
PREFIX = "demo::pkg/mod.py::"


def parse(source: str):
    source = dedent(source)
    return parse_file(FILE, source, clean_source(source))


def component(metadata, local_id: str):
    """Return one component, given the part of its ID after the file's ID."""
    [found] = [c for c in metadata.components if c.component_id == PREFIX + local_id]
    return found


def local_ids(metadata):
    return [c.component_id.removeprefix(PREFIX) for c in metadata.components]


def names(item, *, calls: bool | None = None):
    return {r.name for r in item.references if calls is None or r.is_call == calls}


# Files


def test_file_details_and_json():
    metadata = parse('"""Module."""\n\nx = 1\n')

    assert metadata.file_id == "demo::pkg/mod.py"
    assert (metadata.path, metadata.module_name) == ("pkg/mod.py", "pkg.mod")
    assert metadata.source_root == "."
    assert metadata.docstring == "Module."
    assert (metadata.original_line_count, metadata.cleaned_line_count) == (3, 1)
    assert metadata.cleaned_character_count == len("x = 1\n")
    assert json.loads(json.dumps(metadata.to_dict())) == metadata.to_dict()


def test_empty_file():
    metadata = parse("")

    assert metadata.original_line_count == metadata.cleaned_line_count == 0
    assert metadata.components == metadata.imports == metadata.references == []


def test_module_variables_include_those_in_blocks_and_unpacking():
    metadata = parse(
        """\
        a = b = 1
        c: int
        d, (e, *f) = values
        try:
            g = 1
        except ImportError:
            g = None
        type H = list[int]
        a = 2
        obj.attribute = 1
        def function():
            local = 1
        """
    )

    assert [(v.name, v.annotation, v.value) for v in metadata.variables] == [
        ("a", None, "1"),
        ("b", None, "1"),
        ("c", "int", None),
        ("d", None, None),
        ("e", None, None),
        ("f", None, None),
        ("g", None, "1"),
        ("H", None, "list[int]"),
    ]


def test_long_values_are_shortened():
    value = parse(f"x = {'a' * 1000!r}\n").variables[0].value

    assert len(value) == 500
    assert value.endswith("...")


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("x = 1", (None, True)),
        ("__all__ = []", ([], True)),
        ("__all__: list[str] = ['a']", (["a"], True)),
        ("__all__ = ('a',) + ('b',)", (["a", "b"], True)),
        ("__all__ = ['a']\n__all__ += ['b']", (["a", "b"], True)),
        (
            "__all__ = ['a']\n__all__.extend(['b'])\n__all__.append('c')",
            (["a", "b", "c"], True),
        ),
        ("__all__ = ['a'] + other.__all__", (["a"], False)),
        ("__all__ = ['a', name]", (["a"], False)),
        ("__all__ = ['a']\n__all__.remove('a')", (["a"], False)),
        (
            "if x:\n    __all__ = ['a']\nelse:\n    __all__ = ['a', 'b']",
            (["a", "b"], False),
        ),
    ],
)
def test_exports(source, expected):
    metadata = parse(source)

    assert (metadata.exports, metadata.exports_complete) == expected


# Imports


@pytest.mark.parametrize(
    ("statement", "expected"),
    [
        ("import a", [("a", None, None, 0, "a")]),
        ("import a.b", [("a.b", None, None, 0, "a")]),
        ("import a.b as c", [("a.b", None, "c", 0, "c")]),
        (
            "import hashlib, hmac, pkg.utils",
            [
                ("hashlib", None, None, 0, "hashlib"),
                ("hmac", None, None, 0, "hmac"),
                ("pkg.utils", None, None, 0, "pkg"),
            ],
        ),
        ("from a import b as c, d", [("a", "b", "c", 0, "c"), ("a", "d", None, 0, "d")]),
        ("from . import a", [("", "a", None, 1, "a")]),
        ("from ..a.b import c", [("a.b", "c", None, 2, "c")]),
        ("from a import *", [("a", "*", None, 0, None)]),
    ],
)
def test_import_forms(statement, expected):
    imports = parse(statement).imports

    assert [
        (i.module, i.name, i.alias, i.level, i.local_name) for i in imports
    ] == expected


def test_import_conditions():
    metadata = parse(
        """\
        import normal
        if t.TYPE_CHECKING:
            import checking
        else:
            import running
        if not TYPE_CHECKING:
            import not_checking
        else:
            import also_checking
        try:
            import attempted
        except ImportError:
            import fallback
        finally:
            import final
        if sys.platform == "win32":
            import windows
        elif x:
            import other
        match x:
            case 1:
                import matched
        """
    )

    def having(flag):
        return {i.module for i in metadata.imports if getattr(i, flag)}

    assert len(metadata.imports) == 11
    assert having("type_checking_only") == {"checking", "also_checking"}
    assert having("in_try") == {"attempted", "fallback"}
    assert having("in_condition") == {"windows", "other", "matched"}


def test_import_scope_and_conditions_inside_functions():
    metadata = parse(
        """\
        try:
            def load():
                import lazy
            class Loader:
                import in_class
        except ImportError:
            pass
        """
    )
    lazy, in_class = metadata.imports

    assert (lazy.scope_id, lazy.in_try) == (PREFIX + "load", False)
    assert (in_class.scope_id, in_class.in_try) == (PREFIX + "Loader", True)


# Components


def test_component_kinds_and_parents():
    metadata = parse(
        """\
        class Outer:
            class Inner:
                async def method(self):
                    def helper(): ...
        if condition:
            def conditional(): ...
        """
    )

    assert [
        (c.qualified_name, c.kind, c.parent_id and c.parent_id.removeprefix(PREFIX))
        for c in metadata.components
    ] == [
        ("Outer", ComponentKind.CLASS, None),
        ("Outer.Inner", ComponentKind.CLASS, "Outer"),
        ("Outer.Inner.method", ComponentKind.METHOD, "Outer.Inner"),
        ("Outer.Inner.method.helper", ComponentKind.FUNCTION, "Outer.Inner.method"),
        ("conditional", ComponentKind.FUNCTION, None),
    ]
    assert component(metadata, "Outer.Inner.method").is_async


def test_repeated_names_have_unique_ids():
    metadata = parse(
        """\
        class A:
            @t.overload
            def f(self, x: int): ...
            @overload
            def f(self, x: str): ...
            def f(self, x): ...
            @property
            def p(self): ...
            @p.setter
            def p(self, value): ...
            @p.deleter
            def p(self): ...
        class A:
            def f(self): ...
        @f.register
        def _(x: int): ...
        @f.register
        def _(x: str): ...
        """
    )

    assert local_ids(metadata) == [
        "A",
        "A.f@overload1",
        "A.f@overload2",
        "A.f",
        "A.p",
        "A.p@setter",
        "A.p@deleter",
        "A@2",
        "A@2.f",
        "_",
        "_@2",
    ]
    assert component(metadata, "A.f@overload1").is_overload
    assert not component(metadata, "A.f").is_overload
    assert component(metadata, "A@2.f").qualified_name == "A.f"


def test_docstrings_go_to_the_right_component():
    metadata = parse(
        '''\
        class A:
            """Class."""
        @decorator
        def f():
            """First."""
            return 1
        def f(): ...
        '''
    )

    assert component(metadata, "A").docstring == "Class."
    assert component(metadata, "A").placeholder_added
    assert component(metadata, "f").docstring == "First."
    assert not component(metadata, "f").placeholder_added
    assert component(metadata, "f@2").docstring is None


def test_lines_match_the_original_and_cleaned_files():
    source = dedent(
        '''\
        """Module."""

        @decorator(
            1
        )

        def f():
            """Doc

            more
            """

            return 1

        class Empty:
            """Doc

            more
            """

        x = """a

        b"""
        '''
    )
    cleaned = clean_source(source)
    metadata = parse_file(FILE, source, cleaned)
    original_lines = source.split("\n")
    cleaned_lines = cleaned.text.split("\n")

    def original(item):
        lines = item.lines
        return original_lines[lines.original_start - 1 : lines.original_end]

    def after_cleaning(item):
        lines = item.lines
        return cleaned_lines[lines.cleaned_start - 1 : lines.cleaned_end]

    f, empty = metadata.components
    assert (original(f)[0], original(f)[-1]) == ("@decorator(", "    return 1")
    assert after_cleaning(f) == [
        "@decorator(",
        "    1",
        ")",
        "def f():",
        "    return 1",
    ]
    assert (original(empty)[0], original(empty)[-1]) == ("class Empty:", '    """')
    assert after_cleaning(empty) == ["class Empty:", "    pass"]
    assert after_cleaning(metadata.variables[0]) == ['x = """a', "", 'b"""']


# Classes


def test_class_details():
    metadata = parse(
        """\
        @dataclass(frozen=True)
        class A[T](Base[T], pkg.Mixin, make_base(), metaclass=Meta, **options):
            x: int = 1
            y = 2
            if flag:
                z: str
        """
    )
    a = component(metadata, "A")

    assert a.decorators == ["dataclass(frozen=True)"]
    assert a.signature == (
        "class A[T](Base[T], pkg.Mixin, make_base(), metaclass=Meta, **options)"
    )
    assert [(b.expression, b.name) for b in a.bases] == [
        ("Base[T]", "Base"),
        ("pkg.Mixin", "pkg.Mixin"),
        ("make_base()", None),
    ]
    assert a.keywords == {"metaclass": "Meta", "**": "options"}
    assert [(v.name, v.annotation, v.value) for v in a.class_attributes] == [
        ("x", "int", "1"),
        ("y", None, "2"),
        ("z", "str", None),
    ]


def test_instance_attributes():
    metadata = parse(
        """\
        class A:
            def __init__(this, x):
                this.x: int = x
                this.y, this.z = 1, 2
                other.ignored = 1
                local = 1
                with open(x) as this.file:
                    this.x = 3
                def nested(this):
                    this.ignored = 1
            def later(self):
                self.y = 5
                self.late = None
                self.late += 1
                self.child.ignored = 1
            @classmethod
            def configure(cls):
                cls.shared = True
            @staticmethod
            def static(self):
                self.ignored = 1
        """
    )
    a = component(metadata, "A")

    assert [
        (v.name, v.annotation, v.value, v.defined_in.removeprefix(PREFIX))
        for v in a.instance_attributes
    ] == [
        ("x", "int", "x", "A.__init__"),
        ("y", None, None, "A.__init__"),
        ("z", None, None, "A.__init__"),
        ("file", None, None, "A.__init__"),
        ("late", None, "None", "A.later"),
    ]
    [shared] = a.class_attributes
    assert (shared.name, shared.defined_in) == ("shared", PREFIX + "A.configure")


# Functions


def test_parameters_and_signature():
    metadata = parse(
        """\
        async def f[T: int](a, b: T = None, /, c=1, *args: str, d, e: int = 2, **kw) -> T:
            ...
        """
    )
    f = component(metadata, "f")

    assert [(p.name, p.kind, p.annotation, p.default) for p in f.parameters] == [
        ("a", ParameterKind.POSITIONAL_ONLY, None, None),
        ("b", ParameterKind.POSITIONAL_ONLY, "T", "None"),
        ("c", ParameterKind.POSITIONAL_OR_KEYWORD, None, "1"),
        ("args", ParameterKind.VAR_POSITIONAL, "str", None),
        ("d", ParameterKind.KEYWORD_ONLY, None, None),
        ("e", ParameterKind.KEYWORD_ONLY, "int", "2"),
        ("kw", ParameterKind.VAR_KEYWORD, None, None),
    ]
    assert f.return_annotation == "T"
    assert f.signature == (
        "async def f[T: int](a, b: T=None, /, c=1, *args: str, d, e: int=2, **kw) -> T"
    )


@pytest.mark.parametrize(
    ("definition", "method_type", "receiver"),
    [
        ("def f(self, x): ...", MethodType.INSTANCE, "self"),
        ("def f(this, /, x): ...", MethodType.INSTANCE, "this"),
        ("def f(*args): ...", MethodType.INSTANCE, None),
        ("@classmethod\n    def f(cls, x): ...", MethodType.CLASS, "cls"),
        ("@staticmethod\n    def f(x): ...", MethodType.STATIC, None),
        ("def __new__(cls): ...", MethodType.CLASS, "cls"),
        ("def __init_subclass__(cls): ...", MethodType.CLASS, "cls"),
    ],
)
def test_method_types_and_receivers(definition, method_type, receiver):
    method = parse(f"class A:\n    {definition}\n").components[1]

    assert method.method_type == method_type
    assert [p.name for p in method.parameters if p.is_receiver] == (
        [receiver] if receiver else []
    )


def test_plain_function_has_no_receiver():
    f = component(parse("def f(self): ..."), "f")

    assert f.method_type is None
    assert not f.parameters[0].is_receiver


@pytest.mark.parametrize(
    ("body", "returns_value", "yields"),
    [
        ("pass", False, False),
        ("return", False, False),
        ("return None", False, False),
        ("return 0", True, False),
        ("yield", False, True),
        ("x = yield from y", False, True),
        ("return (lambda: (yield))", True, False),
        ("def g(): return 1", False, False),
        ("class A:\n        def g(self): yield", False, False),
    ],
)
def test_returns_and_yields(body, returns_value, yields):
    f = component(parse(f"def f():\n    {body}\n"), "f")

    assert (f.returns_value, f.yields) == (returns_value, yields)


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("raise ValueError", [("ValueError", False)]),
        ("raise errors.Custom('x') from e", [("errors.Custom", False)]),
        ("raise t.cast(BadSignature, last)", [("BadSignature", False)]),
        ("error = make()\nraise error", [(None, False)]),
        ("raise param('x')", [(None, False)]),
        ("raise type(x)('x')", [(None, False)]),
        ("raise", [(None, True)]),
        ("try: ...\nexcept KeyError: raise", [("KeyError", True)]),
        ("try: ...\nexcept: raise", [(None, True)]),
        (
            "try: ...\nexcept (KeyError, a.B) as e: raise e",
            [("KeyError", True), ("a.B", True)],
        ),
        (
            "try: ...\nexcept KeyError as e:\n  try: ...\n  except OSError: raise e",
            [("KeyError", True)],
        ),
        ("try: ...\nexcept KeyError: raise OSError()", [("OSError", False)]),
        ("def g(): raise ValueError", []),
    ],
)
def test_raised_exceptions(body, expected):
    indented = "\n".join("    " + line for line in body.split("\n"))
    f = component(parse(f"def f(param):\n{indented}\n"), "f")

    assert [(r.exception, r.is_reraise) for r in f.raises] == expected


# References


def test_calls_and_other_uses_are_separate():
    f = component(parse("import pkg\ndef f():\n    pkg.a.b(pkg.VALUE, key=pkg.k)\n"), "f")

    assert names(f, calls=True) == {"pkg.a.b"}
    assert names(f, calls=False) == {"pkg.VALUE", "pkg.k"}


def test_each_name_is_listed_at_its_first_use():
    f = component(parse("import a\n\n\ndef f():\n    a.b()\n\n    a.b()\n"), "f")
    [reference] = f.references

    assert (reference.original_line, reference.cleaned_line) == (5, 3)


def test_builtins_are_left_out_unless_the_file_defines_them():
    metadata = parse("def f():\n    print(len, __file__)\n")
    shadowed = parse("from pkg import print\ndef f():\n    print()\n")

    assert metadata.components[0].references == []
    assert names(shadowed.components[0]) == {"print"}


def test_undefined_names_are_kept_because_of_star_imports():
    f = component(parse("from pkg import *\ndef f():\n    helper()\n"), "f")

    assert names(f) == {"helper"}


@pytest.mark.parametrize(
    "body",
    [
        "json = load()\n    json.x",
        "for json in y(): json.x",
        "with y() as json: json.x",
        "(json := y()).x\n    json.x",
        "[json.x for json in y()]",
        "{json.x: json.y for json in y()}",
        "(lambda json: json.x)(1)",
        "match y():\n        case {'a': json}: json.x",
        "match y():\n        case {**json}: json.x",
        "match y():\n        case [*json]: json.x",
        "try: ...\n    except y() as json: json.x",
        "def g(json): return json.x",
        "[json := 1 for i in y()]\n    json.x",
    ],
)
def test_local_variables_are_not_mistaken_for_imports(body):
    metadata = parse(f"import json\ndef f():\n    {body}\n")

    for item in metadata.components:
        assert not any(name.startswith("json") for name in names(item))


def test_first_iterable_of_a_comprehension_is_outside_it():
    f = component(parse("import x\ndef f():\n    return [x for x in x.items]\n"), "f")

    assert names(f) == {"x.items"}


def test_global_and_nonlocal_names():
    metadata = parse(
        """\
        import pkg
        def outer():
            pkg = 1
            def uses_global():
                global pkg
                pkg.a
            def uses_nonlocal():
                nonlocal pkg
                pkg = pkg.b
        """
    )

    [reference] = component(metadata, "outer.uses_global").references
    assert (reference.name, reference.scope_id) == ("pkg.a", None)
    assert component(metadata, "outer.uses_nonlocal").references == []


def test_references_point_to_the_scope_of_the_import():
    metadata = parse(
        """\
        import outer_import
        def f():
            import lazy
            def g():
                lazy.run()
                outer_import.run()
                g()
        """
    )
    g = component(metadata, "f.g")

    assert {(r.name, r.scope_id) for r in g.references} == {
        ("lazy.run", PREFIX + "f"),
        ("outer_import.run", None),
        ("g", PREFIX + "f"),
    }
    assert metadata.imports[1].scope_id == PREFIX + "f"


def test_optional_import_still_counts_as_an_import():
    metadata = parse(
        """\
        def f():
            try:
                import fast
            except ImportError:
                fast = None
            fast.run()
        """
    )

    assert "fast.run" in names(metadata.components[0])


def test_methods_cannot_see_names_from_the_class_body():
    metadata = parse(
        """\
        import helper
        class A:
            helper = 1
            other = helper
            def method(self):
                helper.run()
        """
    )

    assert names(component(metadata, "A")) == set()
    assert names(component(metadata, "A.method")) == {"helper.run"}


def test_receiver_and_super_references():
    metadata = parse(
        """\
        class A(Base):
            def method(self):
                super().method()
                self.value = self.compute(self)
                def nested():
                    self.later()
        """
    )
    method = component(metadata, "A.method")

    assert {(r.name, r.scope_id, r.is_call) for r in method.references} == {
        ("super().method", None, True),
        ("self.compute", PREFIX + "A.method", True),
    }
    [later] = component(metadata, "A.method.nested").references
    assert (later.name, later.scope_id) == ("self.later", PREFIX + "A.method")


def test_arguments_of_super_are_references():
    metadata = parse(
        """\
        class A(Base):
            def method(self):
                super(A, self).method()
                return super(Other, self).value
        """
    )

    assert names(component(metadata, "A.method")) == {
        "super().method",
        "A",
        "super().value",
        "Other",
    }


def test_assigning_to_an_attribute_uses_its_owner():
    metadata = parse("import settings\nsettings.DEBUG = True\n")

    assert names(metadata) == {"settings"}


def test_augmented_assignment_uses_its_target():
    metadata = parse(
        """\
        import settings
        def f():
            global TOTAL
            TOTAL += 1
            settings.count += 1
            settings.items[0] += 1
            local = 1
            local += 1
        """
    )

    assert names(metadata.components[0]) == {
        "TOTAL",
        "settings.count",
        "settings.items",
    }


def test_headers_belong_to_the_component_and_not_its_parent():
    metadata = parse(
        """\
        class A(Base, metaclass=Meta):
            def make(self): ...
            @decorate(make)
            def f(self, x: Type = DEFAULT) -> Result: ...
        """
    )
    f = component(metadata, "A.f")

    assert names(component(metadata, "A")) == {"Base", "Meta"}
    assert names(f) == {"decorate", "make", "Type", "DEFAULT", "Result"}
    [make] = [r for r in f.references if r.name == "make"]
    assert make.scope_id == PREFIX + "A"


def test_type_parameters_are_not_references():
    metadata = parse(
        """\
        class A[T: Bound = Default](Base[T]):
            def f[U](self, x: T, y: U) -> Local: ...
            class Local: ...
        type Alias[V] = list[V | Other]
        """
    )
    f = component(metadata, "A.f")

    assert names(component(metadata, "A")) == {"Bound", "Default", "Base"}
    assert [(r.name, r.scope_id) for r in f.references] == [("Local", PREFIX + "A")]
    assert names(metadata) == {"Other"}


def test_string_annotations():
    metadata = parse(
        """\
        import pkg
        x: "pkg.X | None" = "pkg.not_a_type"
        def f(
            a: "pkg.A[pkg.B]",
            b: t.Literal["pkg.literal"],
            c: t.Annotated["pkg.C", "pkg.note", pkg.Meta()],
            d: "not valid python",
        ) -> list["pkg.D"]: ...
        """
    )
    f = component(metadata, "f")

    assert names(metadata) == {"pkg.X"}
    assert names(f) == {
        "pkg.A",
        "pkg.B",
        "pkg.C",
        "pkg.D",
        "pkg.Meta",
        "t.Literal",
        "t.Annotated",
    }
    assert {r.name: r.original_line for r in f.references}["pkg.A"] == 4


def test_too_deeply_nested_code_is_an_error():
    cleaned = clean_source("x = 1\n")

    with pytest.raises(SourceError):
        parse_file(FILE, "x = " + " + ".join(["1"] * 20_000) + "\n", cleaned)
