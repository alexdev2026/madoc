"""STUB preprocessor: just enough to drive orchestrator tests on real repos.

The real preprocessor (cleaning, rich metadata, Qdrant ingest) is owned by the
preprocessing/evaluation teammates. Replace this freely as long as the output
satisfies ``madoc.contracts.repo``. Known simplifications:
  * docstrings are removed by deleting their lines (a body left empty gets
    ``pass``); one-line ``def f(): "doc"`` docstrings are left in place and
    flagged in metadata["inline_docstring_kept"]
  * blank lines are NOT removed
  * call resolution is best-effort: plain names bound in the module or by
    internal imports, ``module.name``, and ``self.``/``cls.`` methods of the
    enclosing class and its resolved bases
  * components = module-level functions/classes and class members (any class
    depth); nothing defined inside a function body; no ``typing.overload`` stubs.
    All components are eligible in this stub.
"""

from __future__ import annotations

import ast
import fnmatch
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from madoc.contracts.repo import ComponentRecord, FileRecord, PreprocessResult, RepoIndex

OVERLOAD_NAMES = {"overload", "t.overload", "typing.overload", "typing_extensions.overload"}


# --------------------------------------------------------------------------- helpers


def _dotted(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else None
    return None


def _is_docstring_node(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _scope_bodies(node: ast.AST) -> list[list[ast.stmt]]:
    """Statement lists of compound statements that do NOT open a new scope."""
    out = []
    for attr in ("body", "orelse", "finalbody"):
        b = getattr(node, attr, None)
        if isinstance(b, list) and b and isinstance(b[0], ast.stmt):
            out.append(b)
    for h in getattr(node, "handlers", []) or []:
        out.append(h.body)
    for c in getattr(node, "cases", []) or []:
        out.append(c.body)
    return out


def _iter_defs(stmts: list[ast.stmt]):
    """Yield def/class statements in ``stmts``, descending into if/try/with/for
    blocks but not into function or class bodies."""
    for s in stmts:
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield s
        elif isinstance(s, (ast.If, ast.Try, ast.With, ast.AsyncWith, ast.For, ast.AsyncFor, ast.While)) or (
            hasattr(ast, "TryStar") and isinstance(s, getattr(ast, "TryStar"))
        ) or (hasattr(ast, "Match") and isinstance(s, getattr(ast, "Match"))):
            for body in _scope_bodies(s):
                yield from _iter_defs(body)


def _is_overload(node: ast.AST) -> bool:
    for d in getattr(node, "decorator_list", []):
        target = d.func if isinstance(d, ast.Call) else d
        if _dotted(target) in OVERLOAD_NAMES:
            return True
    return False


def _start_line(node: ast.AST) -> int:
    decos = getattr(node, "decorator_list", [])
    return min([node.lineno] + [d.lineno for d in decos])


# --------------------------------------------------------------------------- cleaning


def strip_docstrings(source: str) -> tuple[str, dict[int, str], list[str], list[int]]:
    """Remove docstrings. Returns (cleaned_source, {original def lineno: text},
    inline_kept_qualnames, cleaned_to_original) where cleaned_to_original[i] is
    the 1-based original line of cleaned line i+1. Module docstring key is 0."""
    tree = ast.parse(source)
    lines = source.splitlines()
    delete: set[int] = set()  # 0-based line indexes
    replace_with_pass: dict[int, str] = {}  # 0-based line -> indentation
    refs: dict[int, str] = {}
    inline_kept: list[str] = []

    def handle(body: list[ast.stmt], owner: ast.AST | None, qualname: str) -> None:
        if not body or not _is_docstring_node(body[0]):
            return
        doc = body[0]
        text = doc.value.value  # type: ignore[attr-defined]
        key = owner.lineno if owner is not None else 0
        if owner is not None and doc.lineno == owner.lineno:
            inline_kept.append(qualname)
            refs[key] = text
            return
        refs[key] = text
        first, last = doc.lineno - 1, doc.end_lineno - 1  # type: ignore[operator]
        # Only delete if the docstring owns its lines entirely.
        if lines[first][: doc.col_offset].strip() or lines[last][doc.end_col_offset :].strip():  # type: ignore[index]
            return
        for i in range(first, last + 1):
            delete.add(i)
        if len(body) == 1:
            replace_with_pass[first] = " " * doc.col_offset

    def walk(stmts: list[ast.stmt], prefix: str, in_function: bool) -> None:
        for node in _iter_defs(stmts):
            q = f"{prefix}{node.name}"
            handle(node.body, node, q)
            if isinstance(node, ast.ClassDef):
                walk(node.body, q + ".", in_function)
            else:
                walk(node.body, q + ".<locals>.", True)

    handle(tree.body, None, "<module>")
    walk(tree.body, "", False)

    out: list[str] = []
    to_orig: list[int] = []
    for i, line in enumerate(lines):
        if i in replace_with_pass:
            out.append(replace_with_pass[i] + "pass")
        elif i in delete:
            continue
        else:
            out.append(line)
        to_orig.append(i + 1)
    cleaned = "\n".join(out) + ("\n" if source.endswith("\n") else "")
    ast.parse(cleaned)  # must stay valid Python
    return cleaned, refs, inline_kept, to_orig


# --------------------------------------------------------------------------- index building


@dataclass
class _ModuleInfo:
    file_id: str
    module: str
    is_package: bool
    tree: ast.Module
    # name -> ("internal", module, attr|None) | ("local", qualname)
    bindings: dict[str, tuple] = field(default_factory=dict)
    imports: list[str] = field(default_factory=list)


def _module_name(rel: PurePosixPath, source_roots: tuple[str, ...]) -> tuple[str, bool]:
    parts = list(rel.parts)
    for root in source_roots:
        rp = PurePosixPath(root).parts
        if tuple(parts[: len(rp)]) == rp:
            parts = parts[len(rp) :]
            break
    is_pkg = parts[-1] == "__init__.py"
    if is_pkg:
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]
    return ".".join(parts), is_pkg


def _resolve_relative(mod: _ModuleInfo, level: int, target: str | None) -> str:
    base = mod.module.split(".") if mod.module else []
    if not mod.is_package:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    if target:
        base = base + target.split(".")
    return ".".join(base)


def build_repo_index(
    root: str | Path,
    repo_id: str,
    include: tuple[str, ...] = ("**/*.py",),
    exclude: tuple[str, ...] = (),
    source_roots: tuple[str, ...] = ("src",),
) -> PreprocessResult:
    root = Path(root)
    paths = sorted(
        p for p in root.rglob("*.py")
        if any(fnmatch.fnmatch(p.relative_to(root).as_posix(), pat) or
               fnmatch.fnmatch(p.relative_to(root).as_posix(), pat.replace("**/", "")) for pat in include)
        and not any(fnmatch.fnmatch(p.relative_to(root).as_posix(), pat) for pat in exclude)
    )

    cleaned: dict[str, str] = {}
    refs_raw: dict[str, dict[int, str]] = {}
    inline: dict[str, list[str]] = {}
    to_orig: dict[str, list[int]] = {}
    mods: dict[str, _ModuleInfo] = {}
    by_module: dict[str, str] = {}

    for p in paths:
        rel = PurePosixPath(p.relative_to(root).as_posix())
        fid = f"{repo_id}::{rel}"
        src = p.read_text(encoding="utf-8")
        cleaned[fid], refs_raw[fid], inline[fid], to_orig[fid] = strip_docstrings(src)
        module, is_pkg = _module_name(rel, source_roots)
        mods[fid] = _ModuleInfo(fid, module, is_pkg, ast.parse(cleaned[fid]))
        by_module[module] = fid

    # ---- components (on CLEANED source) -----------------------------------
    components: dict[str, ComponentRecord] = {}
    comp_nodes: dict[str, tuple[ast.AST, str | None]] = {}  # cid -> (node, parent_cid)
    qual_to_cid: dict[tuple[str, str], str] = {}  # (fid, qualname) -> cid
    overload_counts: dict[str, int] = {}

    for fid, mod in mods.items():
        seen: dict[str, int] = {}
        overload_counts[fid] = 0

        def collect(stmts, prefix: str, parent: str | None, in_class: bool, in_function: bool) -> None:
            for node in _iter_defs(stmts):
                q = f"{prefix}{node.name}"
                if _is_overload(node):
                    overload_counts[fid] += 1
                    continue
                n = seen.get(q, 0) + 1
                seen[q] = n
                qual = q if n == 1 else f"{q}#{n}"
                cid = f"{fid}::{qual}"
                if isinstance(node, ast.ClassDef):
                    kind = "class"
                elif in_class:
                    kind = "async_method" if isinstance(node, ast.AsyncFunctionDef) else "method"
                else:
                    kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
                eligible = not in_function
                comp_nodes[cid] = (node, parent)
                qual_to_cid.setdefault((fid, q), cid)
                components[cid] = ComponentRecord(
                    component_id=cid, file_id=fid, qualname=qual, kind=kind,  # type: ignore[arg-type]
                    start_line=_start_line(node), end_line=node.end_lineno,  # type: ignore[arg-type]
                    eligible=eligible, parent_id=parent,
                )
                if isinstance(node, ast.ClassDef):
                    collect(node.body, q + ".", cid, True, in_function)
                # never descend into function bodies: nested defs are not components

        collect(mod.tree.body, "", None, False, False)

    # ---- imports / bindings ----------------------------------------------
    deps: dict[str, set[str]] = {fid: set() for fid in mods}
    unresolved: dict[str, set[str]] = {fid: set() for fid in mods}
    top_names = {m.split(".")[0] for m in by_module if m}

    for fid, mod in mods.items():
        for node in ast.walk(mod.tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    name = a.name
                    if name in by_module:
                        deps[fid].add(by_module[name])
                        mod.bindings[a.asname or name.split(".")[0]] = ("module", name if a.asname else name.split(".")[0])
                    elif name.split(".")[0] in top_names:
                        unresolved[fid].add(name)
            elif isinstance(node, ast.ImportFrom):
                target = _resolve_relative(mod, node.level, node.module) if node.level else (node.module or "")
                internal = node.level > 0 or target.split(".")[0] in top_names
                if not internal:
                    continue
                for a in node.names:
                    sub = f"{target}.{a.name}" if target else a.name
                    bound = a.asname or a.name
                    if sub in by_module:
                        deps[fid].add(by_module[sub])
                        mod.bindings[bound] = ("module", sub)
                    elif target in by_module:
                        deps[fid].add(by_module[target])
                        mod.bindings[bound] = ("symbol", target, a.name)
                    elif a.name != "*":
                        unresolved[fid].add(sub)
        deps[fid].discard(fid)

    # ---- symbol resolution -------------------------------------------------
    def resolve_symbol(module: str, name: str, hops: int = 0) -> str | None:
        """component_id of top-level ``name`` in ``module``, following re-exports."""
        fid = by_module.get(module)
        if fid is None or hops > 5:
            return None
        cid = qual_to_cid.get((fid, name))
        if cid:
            return cid
        b = mods[fid].bindings.get(name)
        if b and b[0] == "symbol":
            return resolve_symbol(b[1], b[2], hops + 1)
        return None

    def resolve_expr(fid: str, expr: ast.AST) -> str | None:
        if isinstance(expr, ast.Subscript):
            expr = expr.value
        dotted = _dotted(expr)
        if not dotted:
            return None
        head, _, rest = dotted.partition(".")
        local = qual_to_cid.get((fid, head))
        if local and not rest:
            return local
        b = mods[fid].bindings.get(head)
        if not b:
            return None
        if b[0] == "symbol" and not rest:
            return resolve_symbol(b[1], b[2])
        if b[0] == "module":
            modname = b[1]
            parts = rest.split(".") if rest else []
            while parts and f"{modname}.{parts[0]}" in by_module:
                modname = f"{modname}.{parts.pop(0)}"
            if len(parts) == 1:
                return resolve_symbol(modname, parts[0])
        return None

    bases: dict[str, tuple[str, ...]] = {}
    for cid, (node, _) in comp_nodes.items():
        if isinstance(node, ast.ClassDef):
            fid = components[cid].file_id
            rb = [resolve_expr(fid, b) for b in node.bases]
            bases[cid] = tuple(sorted({b for b in rb if b and components.get(b, None) and components[b].kind == "class"}))

    def find_method(cls_cid: str, name: str, seen: set[str] | None = None) -> str | None:
        seen = seen or set()
        if cls_cid in seen:
            return None
        seen.add(cls_cid)
        c = components[cls_cid]
        m = qual_to_cid.get((c.file_id, f"{c.qualname.split('#')[0]}.{name}"))
        if m:
            return m
        for b in bases.get(cls_cid, ()):
            r = find_method(b, name, seen)
            if r:
                return r
        return None

    calls: dict[str, tuple[str, ...]] = {}
    for cid, (node, parent) in comp_nodes.items():
        if isinstance(node, ast.ClassDef):
            calls[cid] = ()
            continue
        fid = components[cid].file_id
        enclosing_cls = parent if parent and components[parent].kind == "class" else None
        found: set[str] = set()
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Call):
                continue
            f = sub.func
            r = None
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ("self", "cls") and enclosing_cls:
                r = find_method(enclosing_cls, f.attr)
            else:
                r = resolve_expr(fid, f)
            if r and r != cid:
                found.add(r)
        calls[cid] = tuple(sorted(found))

    # ---- has_reference + references -------------------------------------
    # refs are keyed by the ORIGINAL line of the def statement; map each
    # component's (cleaned) def line back through cleaned_to_original.
    references: dict[str, str] = {}
    final_components: dict[str, ComponentRecord] = {}
    for cid, c in components.items():
        node, _ = comp_nodes[cid]
        orig_line = to_orig[c.file_id][node.lineno - 1]
        text = refs_raw[c.file_id].get(orig_line)
        if text is not None:
            references[cid] = text
        final_components[cid] = ComponentRecord(
            **{**c.__dict__, "has_reference": text is not None, "bases": bases.get(cid, ()),
               "calls": calls.get(cid, ())}
        )

    files = {
        fid: FileRecord(
            file_id=fid,
            path=fid.split("::", 1)[1],
            module=mods[fid].module,
            source=cleaned[fid],
            internal_dependencies=tuple(sorted(deps[fid])),
            unresolved_imports=tuple(sorted(unresolved[fid])),
            metadata={
                "overload_stubs": overload_counts[fid],
                "inline_docstring_kept": inline[fid],
                "had_module_docstring": 0 in refs_raw[fid],
            },
        )
        for fid in mods
    }
    return PreprocessResult(index=RepoIndex(repo_id=repo_id, files=files, components=final_components),
                            references=references)
