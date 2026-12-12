"""Run specs: one TOML file that says what to run, so plugging in a teammate's
component is a config change, not a code change.

    run_id = "baseline1-v1"                 # optional (generated if missing)
    journal = "runs/journal.sqlite"         # paths are relative to this file
    export_dir = "runs/exports"             # optional: export after every run
    python_path = ["../agents/src"]         # optional: extra import roots

    [index]
    path = "data/itsdangerous/index.json"             # from interop.index_files
    references = "data/itsdangerous/references.json"  # optional, exports only

    [config]                                # any OrchestratorConfig field
    mode = "baseline_1"
    context_window = 32768

    [agents.writer]                         # required
    factory = "madoc_agents.writer:LMStudioWriter"    # "module:attr", called with **options
    options = { model = "qwen2.5-coder-7b-instruct" }
    [agents.worker]                         # required for madoc_d
    [agents.reducer]                        # optional (None: overflow -> CONTEXT_LIMIT)
    [store]                                 # optional, default InMemoryArtifactStore
    factory = "madoc.skeletons.store:SQLiteArtifactStore"
    options = { path = "{spec_dir}/runs/artifacts.sqlite" }  # {spec_dir} = this file's folder
    check_options = { path = "{spec_dir}/runs/check.sqlite", namespace = "check" }  # used by `madoc check`
    [policy.scheduling]                     # optional MADoc-R hooks
    [policy.context]
    [counter]                               # optional, default HeuristicTokenCounter

Loading is strict: unknown keys are errors (typos would otherwise be silently ignored).
In string options, ``{spec_dir}`` is replaced by the spec file's folder (factory
options are otherwise passed through as-is, so a relative path would be relative
to the current directory).
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from madoc.contracts.agents import Agents
from madoc.contracts.repo import RepoIndex
from madoc.contracts.store import ArtifactStore, InMemoryArtifactStore
from madoc.contracts.tokens import HeuristicTokenCounter, TokenCounter
from madoc.interop.index_files import load_index, load_references
from madoc.orchestration.config import OrchestratorConfig


class SpecError(ValueError):
    """The run spec is malformed or names something that cannot be loaded."""


@dataclass(frozen=True)
class FactoryRef:
    target: str  # "package.module:attribute"
    options: dict[str, Any] = field(default_factory=dict)

    def build(self) -> Any:
        return load_object(self.target)(**self.options)


def _substitute(options: dict[str, Any], spec_dir: Path) -> dict[str, Any]:
    def sub(v: Any) -> Any:
        if isinstance(v, str):
            return v.replace("{spec_dir}", str(spec_dir))
        if isinstance(v, list):
            return [sub(x) for x in v]
        if isinstance(v, dict):
            return {k: sub(x) for k, x in v.items()}
        return v
    return {k: sub(v) for k, v in options.items()}


@dataclass(frozen=True)
class RunSpec:
    source: Path
    index: Path
    journal: Path
    config: OrchestratorConfig
    writer: FactoryRef
    worker: FactoryRef | None = None
    reducer: FactoryRef | None = None
    references: Path | None = None
    export_dir: Path | None = None
    run_id: str | None = None
    store: FactoryRef | None = None
    store_check: FactoryRef | None = None  # the store pointed at a TEST target, for `madoc check`
    scheduling_policy: FactoryRef | None = None
    context_policy: FactoryRef | None = None
    counter: FactoryRef | None = None
    python_path: tuple[Path, ...] = ()


@dataclass
class RunParts:
    """Everything ``executor.run`` needs, built from a spec."""

    index: RepoIndex
    agents: Agents
    store: ArtifactStore
    counter: TokenCounter
    policy: Any = None
    context_policy: Any = None
    references: dict[str, str] | None = None


_TOP = {"run_id", "journal", "export_dir", "python_path", "index", "config", "agents", "store", "policy", "counter"}
_CONFIG_FIELDS = {f.name for f in dataclasses.fields(OrchestratorConfig)}


def load_object(target: str) -> Any:
    module, sep, attr = target.partition(":")
    if not sep or not module or not attr:
        raise SpecError(f"factory {target!r} must look like 'package.module:attribute'")
    try:
        obj: Any = importlib.import_module(module)
    except ImportError as e:
        raise SpecError(f"cannot import {module!r} for {target!r}: {e}") from e
    for part in attr.split("."):
        try:
            obj = getattr(obj, part)
        except AttributeError as e:
            raise SpecError(f"{module!r} has no attribute {attr!r}") from e
    if not callable(obj):
        raise SpecError(f"{target!r} is not callable")
    return obj


def _keys(table: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise SpecError(f"{where}: unknown key(s) {unknown}; allowed: {sorted(allowed)}")


def _factory(raw: Any, where: str, spec_dir: Path, extra: frozenset[str] = frozenset()) -> FactoryRef | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise SpecError(f"{where} must be a table with 'factory' and optional 'options'")
    _keys(raw, {"factory", "options"} | extra, where)
    if not isinstance(raw.get("factory"), str):
        raise SpecError(f"{where}.factory must be a 'module:attr' string")
    options = raw.get("options", {})
    if not isinstance(options, dict):
        raise SpecError(f"{where}.options must be a table")
    return FactoryRef(raw["factory"], _substitute(dict(options), spec_dir))


def load_spec(path: str | Path) -> RunSpec:
    path = Path(path).resolve()
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as e:
        raise SpecError(f"{path}: {e}") from e
    _keys(raw, _TOP, str(path))
    base = path.parent

    def rel(value: Any, where: str) -> Path:
        if not isinstance(value, str):
            raise SpecError(f"{where} must be a path string")
        return (base / value).resolve()

    index = raw.get("index")
    if not isinstance(index, dict) or "path" not in index:
        raise SpecError("[index] with a 'path' is required")
    _keys(index, {"path", "references"}, "[index]")
    config_raw = raw.get("config", {})
    _keys(config_raw, _CONFIG_FIELDS, "[config]")
    try:
        config = OrchestratorConfig(**config_raw)
    except TypeError as e:
        raise SpecError(f"[config]: {e}") from e
    if config.mode not in ("madoc_d", "baseline_1", "baseline_2"):
        raise SpecError(f"[config] mode {config.mode!r} is not madoc_d, baseline_1 or baseline_2")

    agents = raw.get("agents", {})
    _keys(agents, {"worker", "writer", "reducer"}, "[agents]")
    writer = _factory(agents.get("writer"), "[agents.writer]", base)
    if writer is None:
        raise SpecError("[agents.writer] is required")
    worker = _factory(agents.get("worker"), "[agents.worker]", base)
    if worker is None and config.mode == "madoc_d":
        raise SpecError("[agents.worker] is required for mode madoc_d")
    policy = raw.get("policy", {})
    _keys(policy, {"scheduling", "context"}, "[policy]")
    run_id = raw.get("run_id")
    if run_id is not None and not isinstance(run_id, str):
        raise SpecError("run_id must be a string")
    python_path = raw.get("python_path", [])
    if not isinstance(python_path, list):
        raise SpecError("python_path must be a list of paths")

    return RunSpec(
        source=path,
        index=rel(index["path"], "[index].path"),
        references=rel(index["references"], "[index].references") if "references" in index else None,
        journal=rel(raw.get("journal", "journal.sqlite"), "journal"),
        export_dir=rel(raw["export_dir"], "export_dir") if "export_dir" in raw else None,
        run_id=run_id,
        config=config,
        writer=writer,
        worker=worker,
        reducer=_factory(agents.get("reducer"), "[agents.reducer]", base),
        store=_factory(raw.get("store"), "[store]", base, frozenset({"check_options"})),
        store_check=_store_check(raw.get("store"), base),
        scheduling_policy=_factory(policy.get("scheduling"), "[policy.scheduling]", base),
        context_policy=_factory(policy.get("context"), "[policy.context]", base),
        counter=_factory(raw.get("counter"), "[counter]", base),
        python_path=tuple(rel(p, "python_path") for p in python_path),
    )


def _store_check(raw: Any, spec_dir: Path) -> FactoryRef | None:
    if not isinstance(raw, dict) or "check_options" not in raw:
        return None
    if not isinstance(raw["check_options"], dict):
        raise SpecError("[store].check_options must be a table")
    return FactoryRef(raw["factory"], _substitute(dict(raw["check_options"]), spec_dir))


def build_parts(spec: RunSpec, *, with_references: bool = False, with_store: bool = True) -> RunParts:
    """Import and construct every component the spec names (``with_store=False``:
    leave the run's real store untouched and use an in-memory one)."""
    for p in reversed(spec.python_path):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    refs = None
    if with_references and spec.references is not None:
        repo_id, refs = load_references(spec.references)
    index = load_index(spec.index)
    if refs is not None and repo_id != index.repo_id:
        raise SpecError(f"references are for repo {repo_id!r}, index is {index.repo_id!r}")
    writer = spec.writer.build()
    worker = spec.worker.build() if spec.worker else None
    return RunParts(
        index=index,
        agents=Agents(worker=worker, writer=writer,  # type: ignore[arg-type]  # worker unused in baselines
                      reducer=spec.reducer.build() if spec.reducer else None),
        store=spec.store.build() if spec.store and with_store else InMemoryArtifactStore(),
        counter=spec.counter.build() if spec.counter else HeuristicTokenCounter(),
        policy=spec.scheduling_policy.build() if spec.scheduling_policy else None,
        context_policy=spec.context_policy.build() if spec.context_policy else None,
        references=refs,
    )
