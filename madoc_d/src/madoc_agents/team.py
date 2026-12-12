"""The teammates' worker and writer agents, run by the MADoc orchestrator.

Their code ("MADoc - Worker + Writer", the ``MADoc/`` repository) is the ground
truth: this module calls their ``agents.worker.analyse_file`` and
``agents.writer.write_docstring`` unchanged, with their prompts, chunking,
re-asking, reducer, response parsing, model profiles and memory budget. The
orchestrator only schedules, retries, journals and exports. Use it with
``context_owner = "agent"`` (see ``OrchestratorConfig``):

* requests carry the dependency artifacts the task may read, and the agents
  choose from them exactly as in their own runs;
* their database (a working COPY) supplies the cleaned source and metadata, so
  IDs, lines and dependencies are theirs. Original docstrings are cleared from
  the metadata before an agent sees it.

Baselines use the same writer prompt and settings as their
``experiments/baseline_1.py`` / ``baseline_2.py``: the component's source, plus
(Baseline 2) the full cleaned source of every direct and indirect dependency.

Outcomes, matching their runs:

  | their result                                   | orchestrator gets        |
  |------------------------------------------------|--------------------------|
  | docstring / artifact (even with missing parts) | success                  |
  | reply that is not a usable docstring           | FatalAgentError (final, as in their runs: retrying a temperature-0 reply would make the model look better than it is), unless ``rerun_unusable`` (below) |
  | context limit                                  | ContextOverflowError -> CONTEXT_LIMIT |
  | model error with no reply, LM Studio down      | TransientAgentError (retried with backoff) |
  | worker: every call failed with a model error   | TransientAgentError      |

``rerun_unusable = true`` (writer, ``madoc_d`` only) adds MADoc-R's writer rule as a fixed
rule (their report, section 4.6): a reply that cannot be used is asked again with less
context, attempt 2 with the dependency records only (no file), attempt 3 with the target
only, each time with the earlier reply and their feedback message. Inside one task, so the
attempts' calls and tokens count for it. Context limits and model errors are not rerun.

``writer_prompt = "contract"`` (``madoc_d`` only) is an experiment, not their
system: their writer prompt with one block replaced (``madoc_agents.writer_prompts``). Their
``write_docstring`` reads the prompt from ``agents.writer.SYSTEM_PROMPT`` when it runs, so the
writer sets that name for the process (their files are not changed); one prompt per process,
and every request checks it. The default, ``"team"``, is their prompt unchanged.

Usage is summed from their per-call ``AgentCall`` log. With ``calls_log`` set,
every call (prompt hash, response, tokens, timing) is appended as JSON lines.

Spec usage (one shared runtime per process for equal ``runtime`` options, as
their README requires one ``AgentCaller`` and ``MemoryBudget`` per run):

    python_path = ["/path/to/MADoc"]          # their repository
    [agents.worker]
    factory = "madoc_agents.team:TeamWorker"
    options = { database = "/path/work/team.db", base_url = "http://127.0.0.1:1234/v1" }
    [agents.writer]
    factory = "madoc_agents.team:TeamWriter"
    options = { mode = "madoc_d", database = "...", base_url = "..." }
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from madoc.contracts.agents import (
    AgentError,
    AgentOutput,
    ComponentSemantics,
    ContextOverflowError,
    DocstringResult,
    FatalAgentError,
    SemanticArtifact,
    TransientAgentError,
    Usage,
    WorkerRequest,
    WriterRequest,
)

try:  # their repository must be on sys.path (spec: python_path) and Python >= 3.12
    from agents.calls import AgentCaller, hash_messages
    from agents.schemas import StoredComponent, StoredFileArtifact
    from agents.worker import analyse_file
    from agents.worker_prompt import SYSTEM_PROMPT as WORKER_PROMPT
    import agents.writer as _their_writer
    from agents.writer import OUTPUT_TOKENS, select_dependencies, write_docstring
    from experiments.baseline_2 import create_context as baseline2_context
    from llm.client import ContextLimitError, ModelClient, ModelError, ModelUnavailableError
    from llm.models import PROFILES, Role, check_models, count_tokens
    from orchestrator.budget import DEFAULT_LIMIT_GIB, MemoryBudget
    from storage.database import AgentCall, Database, GeneratedDocstring
    from writer.messages import create_messages
    from writer.prompt import SYSTEM_PROMPT as WRITER_PROMPT
    from writer.response import read_response
except ImportError as e:  # pragma: no cover - depends on the environment
    raise ImportError(
        f"madoc_agents.team needs the teammates' MADoc repository on sys.path (spec python_path) "
        f"and Python >= 3.12 with pydantic and tokenizers (pip install -e '.[team]'): {e}") from e

from madoc_agents.writer_prompts import VARIANTS as PROMPT_VARIANTS, writer_prompt as _writer_prompt  # noqa: E402

MODES = ("madoc_d", "baseline_1", "baseline_2")
# MADoc-R's writer feedback message (their report, section 4.6: agents/writer.py).
RERUN_FEEDBACK = ("That reply cannot be used: {reason}. Reply again with only the docstring for the {kind} "
                  "`{name}`: its text, without the code, without quotes and without a code block.")
_ROLE_NAMES = {"worker": Role.WORKER, "writer": Role.WRITER, "reducer": Role.REDUCER,
               "orchestrator": Role.ORCHESTRATOR}


# --------------------------------------------------------------------------- shared runtime


class TeamRuntime:
    """One per process and settings: their AgentCaller (client + memory budget,
    shared by every thread), read access to their database, and the call log."""

    def __init__(self, *, database: str, base_url: str, timeout_s: float, memory_limit_gib: float,
                 profiles: Mapping[str, Mapping[str, Any]], tokenizers_dir: str | None,
                 calls_log: str | None) -> None:
        self.database = str(Path(database).expanduser())
        if not Path(self.database).is_file():
            raise FileNotFoundError(f"team database not found: {self.database} "
                                    "(use a working copy of their data/madoc.db)")
        self.profiles = _profiles(profiles, tokenizers_dir)
        self.base_url = base_url
        self.timeout_s = timeout_s
        self.memory_limit_gib = memory_limit_gib
        self.caller = AgentCaller(ModelClient(base_url, timeout=timeout_s), MemoryBudget(memory_limit_gib),
                                  self.profiles)
        self.calls_log = Path(calls_log).expanduser() if calls_log else None
        self._local = threading.local()
        self._lock = threading.Lock()
        self._files: dict[str, tuple[str, Any]] = {}
        self._deps: dict[str, list[str]] = {}
        self.team_commit = _git_commit(Path(_module_root()))

    def db(self) -> Database:
        """This thread's connection (their Database must not cross threads)."""
        db = getattr(self._local, "db", None)
        if db is None:
            db = self._local.db = Database(self.database)
        return db

    def file(self, file_id: str) -> tuple[str, Any]:
        """(cleaned source, FileMetadata without original docstrings), cached."""
        with self._lock:
            hit = self._files.get(file_id)
        if hit is not None:
            return hit
        db = self.db()
        metadata = db.get_metadata(file_id)
        # Their agents never show docstring fields to a model, but the original
        # docstrings must not even reach agent code (contract: references are for
        # evaluation only).
        metadata.docstring = None
        for comp in metadata.components:
            comp.docstring = None
        hit = (db.get_cleaned_source(file_id), metadata)
        with self._lock:
            self._files.setdefault(file_id, hit)
            return self._files[file_id]

    def all_dependencies(self, file_id: str) -> list[str]:
        with self._lock:
            hit = self._deps.get(file_id)
        if hit is None:
            hit = self.db().get_all_dependencies(file_id)
            with self._lock:
                self._deps[file_id] = hit
        return hit

    def usage(self, log: list[AgentCall], task_id: str) -> Usage:
        """Usage of one agent invocation, from their call log; appends the log
        to ``calls_log`` (JSON lines) if set."""
        sent = [c for c in log if not (c.response is None and c.seconds is None and c.waited_seconds == 0.0
                                       and (c.error or "").startswith("about "))]
        usage = Usage(sum(c.input_tokens or 0 for c in log), sum(c.output_tokens or 0 for c in log),
                      len(sent), sum(c.seconds or 0.0 for c in log))
        if self.calls_log is not None and log:
            lines = "".join(json.dumps({"orchestrator_task": task_id, **dataclasses.asdict(c)}) + "\n"
                            for c in log)
            with self._lock:
                self.calls_log.parent.mkdir(parents=True, exist_ok=True)
                with self.calls_log.open("a", encoding="utf-8") as fh:
                    fh.write(lines)
        return usage

    def self_check(self, index: Any, roles: list[Any]) -> list[str]:
        """Problems that would stop a run: index components missing from the
        database, missing tokenizers, models not loaded at their full context
        (their own ``check_models``, with a probe that thinking is off)."""
        problems: list[str] = []
        for fid in sorted(index.files):
            try:
                _, metadata = self.file(fid)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{fid}: not readable from {self.database}: {e}")
                continue
            have = {c.component_id for c in metadata.components}
            problems += [f"{c}: not in the team database" for c in sorted(index.components)
                         if index.components[c].file_id == fid and c not in have]
        for role in roles:
            profile = self.profiles[role]
            try:
                count_tokens(profile, "tokenizer check")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{role}: tokenizer {profile.folder / 'tokenizer.json'} unusable: {e}")
        problems += [f"model: {p}" for p in check_models(self.caller.client, [self.profiles[r] for r in roles],
                                                         probe=True)]
        return problems

    def describe(self) -> dict[str, Any]:
        return {
            "implementation": "teammates' MADoc worker/writer (MADoc - Worker + Writer)",
            "team_commit": self.team_commit,
            "base_url": self.base_url,
            "timeout_s": self.timeout_s,
            "memory_limit_gib": self.memory_limit_gib,
            "database": Path(self.database).name,
            "profiles": {str(r): {"identifier": p.identifier, "model_key": p.model_key,
                                  "context_length": p.context_length, "parallel": p.parallel}
                         for r, p in sorted(self.profiles.items(), key=lambda kv: str(kv[0]))},
            "worker_prompt_sha256": _sha(WORKER_PROMPT),
            "writer_prompt_sha256": _sha(WRITER_PROMPT),
            "writer_output_tokens": OUTPUT_TOKENS,
        }


_RUNTIMES: dict[str, TeamRuntime] = {}
_RUNTIMES_LOCK = threading.Lock()


def runtime(*, database: str, base_url: str | None = None, timeout_s: float = 3600,
            memory_limit_gib: float | None = None, profiles: Mapping[str, Mapping[str, Any]] | None = None,
            tokenizers_dir: str | None = None, calls_log: str | None = None) -> TeamRuntime:
    """The shared runtime for these settings (worker and writer get the same one).

    Machine-specific settings left out of the spec come from the environment, so
    one spec serves a Mac and a Linux GPU node (describe() records the values used):
      MADOC_TEAM_BASE_URL    default http://127.0.0.1:1234/v1 (LM Studio)
      MADOC_TEAM_MEMORY_GIB  their MemoryBudget limit, default 22 (their 48 GB Mac)
      MADOC_TEAM_TOKENIZERS  folder holding <their model folder name>/tokenizer.json;
                             default: their LM Studio model folders"""
    base_url = base_url or os.environ.get("MADOC_TEAM_BASE_URL", "http://127.0.0.1:1234/v1")
    if memory_limit_gib is None:
        memory_limit_gib = float(os.environ.get("MADOC_TEAM_MEMORY_GIB", DEFAULT_LIMIT_GIB))
    tokenizers_dir = tokenizers_dir or os.environ.get("MADOC_TEAM_TOKENIZERS") or None
    settings = dict(database=database, base_url=base_url, timeout_s=timeout_s,
                    memory_limit_gib=memory_limit_gib, profiles=dict(profiles or {}),
                    tokenizers_dir=tokenizers_dir, calls_log=calls_log)
    key = json.dumps(settings, sort_keys=True, default=str)
    with _RUNTIMES_LOCK:
        if key not in _RUNTIMES:
            _RUNTIMES[key] = TeamRuntime(**settings)
        return _RUNTIMES[key]


# --------------------------------------------------------------------------- agents


class TeamWorker:
    """``WorkerAgent`` over their ``analyse_file`` (one whole file per request:
    their worker splits large files itself)."""

    def __init__(self, **runtime_options: Any) -> None:
        self.rt = runtime(**runtime_options)

    def describe(self) -> dict[str, Any]:
        return {"role": "worker", **self.rt.describe()}

    def self_check(self, index: Any) -> list[str]:
        return self.rt.self_check(index, [Role.WORKER])

    def analyze(self, request: WorkerRequest) -> AgentOutput[SemanticArtifact]:
        if request.chunk is not None:
            raise FatalAgentError("the team worker splits files itself: run with context_owner = 'agent'")
        source, metadata = self.rt.file(request.file_id)
        log: list[AgentCall] = []
        try:
            result = analyse_file(self.rt.caller, WORKER_PROMPT, source, metadata,
                                  _StoredArtifacts(request.artifacts), log)
        except ModelUnavailableError as e:
            raise _with(TransientAgentError(f"LM Studio unreachable: {e}"), self.rt.usage(log, request.task_id))
        usage = self.rt.usage(log, request.task_id)
        art = result.artifact
        explained = {c.component_id for c in art.components}
        if request.target_component_ids and not explained & set(request.target_component_ids) and result.errors:
            errors = [e.removeprefix("retry: ") for e in result.errors]
            if all(e.startswith("context limit") for e in errors):
                raise _with(ContextOverflowError("; ".join(errors)[:500]), usage)
            if any(e.startswith("model error") for e in errors):
                raise _with(TransientAgentError("; ".join(errors)[:500]), usage)
            # Every reply was unusable (schema, cut off): their runs record that, not retry.
        value = SemanticArtifact(
            file_id=request.file_id,
            purpose=art.purpose,
            components=tuple(ComponentSemantics(c.component_id, c.model_dump(exclude={"component_id"}))
                             for c in art.components),
            metadata={"missing": list(art.missing), "conflicts": list(art.conflicts),
                      "errors": list(result.errors), "chunks": result.chunks},
        )
        return AgentOutput(value, usage)


class TeamWriter:
    """``WriterAgent``: their MADoc writer (``mode="madoc_d"``) or their baseline
    requests (``"baseline_1"`` / ``"baseline_2"``). ``mode`` equals the run's
    ``[config].mode``."""

    def __init__(self, *, mode: str = "madoc_d", rerun_unusable: bool = False, writer_prompt: str = "team",
                 **runtime_options: Any) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
        if rerun_unusable and mode != "madoc_d":
            raise ValueError("rerun_unusable is MADoc's writer rule; the baselines send one request")
        if writer_prompt not in PROMPT_VARIANTS:
            raise ValueError(f"writer_prompt must be one of {PROMPT_VARIANTS}, not {writer_prompt!r}")
        if writer_prompt != "team" and mode != "madoc_d":
            raise ValueError("writer prompt variants are experiments on MADoc's writer; the baselines keep theirs")
        self.mode = mode
        self.rerun_unusable = rerun_unusable
        self.writer_prompt = writer_prompt
        self.prompt = _writer_prompt(writer_prompt, WRITER_PROMPT)
        _their_writer.SYSTEM_PROMPT = self.prompt  # what their write_docstring sends (one prompt per process)
        self.rt = runtime(**runtime_options)

    def describe(self) -> dict[str, Any]:
        rule = {"rerun_unusable": "records only, then target only (MADoc-R's rule)"} if self.rerun_unusable else {}
        # After the runtime's description, which records their prompt's hash under the same key.
        return {"role": "writer", "mode": self.mode, **rule, **self.rt.describe(),
                "writer_prompt": self.writer_prompt, "writer_prompt_sha256": _sha(self.prompt)}

    def self_check(self, index: Any) -> list[str]:
        # The MADoc writer may call the reducer (only if an input exceeds the
        # writer's context; never on their sample), so its model must be loaded too.
        roles = [Role.WRITER, Role.REDUCER] if self.mode == "madoc_d" else [Role.WRITER]
        if os.environ.get("MADOC_TEAM_NO_REDUCER") == "1" and Role.REDUCER in roles:
            # One GPU (Great Lakes): the reducer is not loaded. A writer input
            # over the writer's context then fails (recorded), instead of being reduced.
            print("note: MADOC_TEAM_NO_REDUCER=1: the reducer is not checked; inputs over "
                  "the writer's context will fail instead of being reduced", file=sys.stderr)
            roles = [Role.WRITER]
        return self.rt.self_check(index, roles)

    def write(self, request: WriterRequest) -> AgentOutput[DocstringResult]:
        cid = request.component_id
        file_id = cid.rpartition("::")[0]
        source, metadata = self.rt.file(file_id)
        component = next((c for c in metadata.components if c.component_id == cid), None)
        if component is None:
            raise FatalAgentError(f"{cid} is not in the team database")
        component_source = self.rt.db().get_component_source(cid)
        log: list[AgentCall] = []
        if _their_writer.SYSTEM_PROMPT is not self.prompt:
            raise FatalAgentError(f"another writer in this process changed the writer prompt "
                                  f"(this one uses {self.writer_prompt!r}); run one prompt per process")
        if self.mode == "madoc_d":
            artifacts = _StoredArtifacts(request.artifacts)
            result = write_docstring(self.rt.caller, component, component_source, source, metadata,
                                     artifacts, log).docstring
            if self.rerun_unusable:
                result = self._rerun(request.task_id, component, component_source, metadata, artifacts, result, log)
        else:
            result = self._baseline(request.task_id, component, component_source, file_id, log)
        usage = self.rt.usage(log, request.task_id)
        if result.docstring is not None:
            return AgentOutput(DocstringResult(cid, result.docstring), usage)
        error = result.error or "no docstring"
        if error.startswith("context limit"):
            raise _with(ContextOverflowError(error[:500]), usage)
        if result.response is None:  # the model never replied: a model or reducer error
            raise _with(TransientAgentError(error[:500]), usage)
        raise _with(FatalAgentError(f"unusable reply: {error[:300]}"), usage)

    def _rerun(self, task_id: str, component: Any, component_source: str, metadata: Any, artifacts: Any,
               result: GeneratedDocstring, log: list[AgentCall]) -> GeneratedDocstring:
        """MADoc-R's rule for a reply that cannot be used: ask again with less context (the
        dependency records without the file, then the target alone), adding the earlier
        reply and the feedback message. Not for a context limit or a model error (no reply)."""
        if result.docstring is not None or result.response is None or (result.error or "").startswith("context limit"):
            return result
        records, _ = select_dependencies(metadata, component.component_id, artifacts)
        contexts = [f"<dependencies>\n{records}\n</dependencies>"] if records else []
        contexts.append(None)  # the target only (Baseline 1's input)
        for context in contexts:
            messages = create_messages(self.prompt, component, component_source, context)
            messages += [{"role": "assistant", "content": result.response or ""},
                         {"role": "user", "content": RERUN_FEEDBACK.format(
                             reason=result.error, kind=component.kind, name=component.name)}]
            try:
                response = self.rt.caller.call(log, Role.WRITER, task_id, messages, max_tokens=OUTPUT_TOKENS)
            except ContextLimitError:
                return result  # the earlier unusable reply stands
            except ModelError as e:  # no reply: a transient error, so the executor retries the task
                return GeneratedDocstring(component.component_id, hash_messages(messages), None, error=str(e))
            docstring, error = read_response(response.text, response.finish_reason)
            result = GeneratedDocstring(component.component_id, hash_messages(messages), docstring, error=error,
                                        response=response.text, finish_reason=response.finish_reason)
            if docstring is not None:
                break
        return result

    def _baseline(self, task_id: str, component: Any, component_source: str, file_id: str,
                  log: list[AgentCall]) -> GeneratedDocstring:
        """Their baseline request, sent through the shared caller (same settings
        as ``ModelSettings(model)``: 1024 output tokens, temperature 0, seed 0)."""
        context = None
        if self.mode == "baseline_2":
            context = baseline2_context(self.rt.db(), self.rt.all_dependencies(file_id))
        messages = create_messages(self.prompt, component, component_source, context)
        try:
            response = self.rt.caller.call(log, Role.WRITER, task_id, messages, max_tokens=OUTPUT_TOKENS)
        except ContextLimitError as e:
            return GeneratedDocstring(component.component_id, "", None, error=f"context limit: {e}")
        except ModelError as e:  # includes ModelUnavailableError
            return GeneratedDocstring(component.component_id, "", None, error=str(e))
        docstring, error = read_response(response.text, response.finish_reason)
        return GeneratedDocstring(component.component_id, "", docstring, error=error, response=response.text,
                                  finish_reason=response.finish_reason)


# --------------------------------------------------------------------------- helpers


class _StoredArtifacts(Mapping[str, Any]):
    """Their view of the run's artifacts: ``StoredFileArtifact`` by file ID,
    converted on lookup (lookups still go through the orchestrator's recording
    mapping, so the manifest shows what was read)."""

    def __init__(self, artifacts: Mapping[str, SemanticArtifact]) -> None:
        self._artifacts = artifacts

    def __getitem__(self, file_id: str) -> Any:
        return to_stored(self._artifacts[file_id])

    def __iter__(self) -> Iterator[str]:
        return iter(self._artifacts)

    def __len__(self) -> int:
        return len(self._artifacts)


def to_stored(art: SemanticArtifact) -> Any:
    """A SemanticArtifact written by TeamWorker, back as their StoredFileArtifact."""
    try:
        return StoredFileArtifact(
            file_id=art.file_id, purpose=art.purpose,
            components=[StoredComponent(component_id=c.component_id, **dict(c.data)) for c in art.components],
            missing=list(art.metadata.get("missing", [])), conflicts=list(art.metadata.get("conflicts", [])))
    except Exception as e:  # noqa: BLE001 - e.g. an artifact written by another worker
        raise FatalAgentError(f"artifact of {art.file_id} is not a team worker artifact: {e}") from e


def _profiles(overrides: Mapping[str, Mapping[str, Any]], tokenizers_dir: str | None) -> dict[Any, Any]:
    """Their PROFILES, with per-role overrides (identifier, model_key, folder,
    context_length, parallel, ...). ``tokenizers_dir`` relocates every profile's
    tokenizer folder to ``tokenizers_dir / <their folder name>`` (GGUF downloads
    carry no tokenizer.json, so it is fetched separately on Linux)."""
    profiles = dict(PROFILES)
    if tokenizers_dir:
        root = Path(tokenizers_dir).expanduser()
        profiles = {r: dataclasses.replace(p, folder=root / p.folder.name) for r, p in profiles.items()}
    for name, changes in sorted(overrides.items()):
        if name not in _ROLE_NAMES:
            raise ValueError(f"profiles: unknown role {name!r} (one of {sorted(_ROLE_NAMES)})")
        changes = dict(changes)
        if "folder" in changes:
            changes["folder"] = Path(changes["folder"]).expanduser()
        role = _ROLE_NAMES[name]
        profiles[role] = dataclasses.replace(profiles[role], **changes)
    return profiles


def _with(error: AgentError, usage: Usage) -> AgentError:
    error.usage = usage  # type: ignore[attr-defined]  # the executor records what a failed attempt spent
    return error


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _module_root() -> str:
    import agents  # their package

    return str(Path(agents.__file__).resolve().parents[1])


def _git_commit(repo: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10, check=False)
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
