"""Command line: ``madoc <command>`` (or ``python -m madoc``).

    madoc run SPEC [--run-id ID] [--resume] [--retry-failed] [--dry-run]
    madoc export SPEC --run-id ID [--out DIR]
    madoc check SPEC             index contract + conformance kits on every component the spec names
    madoc check-index INDEX.json
    madoc stub-index ROOT --repo-id ID --out DIR    index.json + references.json from the STUB preprocessor
    madoc evaluate EXPORT_DIR... [--out report.json]  SKELETON evaluation (stand-in for the real one)
    madoc mock-llm [--port 1234]                    mock OpenAI-compatible server (no GPU needed)

``--dry-run`` swaps the spec's agents, policies and store for the fake agents
and uses a throwaway journal: no LLM is called, but planning, budgets and
context limits are real, so it shows what a real run will hit.

Exit codes: 0 ok; 1 problems found / run stopped by the failure policy;
2 bad arguments or spec; 130 interrupted (resume with --resume).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from madoc.interop.index_check import InvalidIndexError, check_index
from madoc.interop.index_files import IndexFormatError, load_index
from madoc.orchestration.errors import ResumeMismatch
from madoc.runspec import RunSpec, SpecError, build_parts, load_spec


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="madoc", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run (or resume) the run a spec describes")
    p.add_argument("spec", type=Path)
    p.add_argument("--run-id", help="overrides the spec's run_id")
    p.add_argument("--resume", action="store_true", help="continue an interrupted or finished run")
    p.add_argument("--retry-failed", action="store_true", help="with --resume: give failed tasks new attempts")
    p.add_argument("--dry-run", action="store_true", help="fake agents, throwaway journal: no LLM calls")

    p = sub.add_parser("export", help="write the evaluation files for one run")
    p.add_argument("spec", type=Path)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out", type=Path, help="default: <export_dir>/<run_id> from the spec")

    p = sub.add_parser("check", help="check the index and every component a spec names")
    p.add_argument("spec", type=Path)

    p = sub.add_parser("check-index", help="check an index.json against the RepoIndex contract")
    p.add_argument("index", type=Path)

    p = sub.add_parser("stub-index", help="write index.json/references.json with the stub preprocessor "
                                          "(stand-in until the real preprocessor exists)")
    p.add_argument("root", type=Path)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--include", action="append", help="glob relative to ROOT (repeatable), default **/*.py")
    p.add_argument("--source-root", action="append", help="e.g. src (repeatable), default: none")

    p = sub.add_parser("evaluate", help="SKELETON evaluation of one or more export directories")
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, help="also write the full report as JSON")

    p = sub.add_parser("mock-llm", help="serve a mock OpenAI-compatible API until Ctrl-C")
    p.add_argument("--port", type=int, default=1234)
    p.add_argument("--context-chars", type=int, help="reject prompts longer than this (emulated context window)")
    p.add_argument("--delay-s", type=float, default=0.0, help="seconds added to every request")

    args = parser.parse_args(argv)
    try:
        return {"run": _run, "export": _export, "check": _check, "check-index": _check_index,
                "stub-index": _stub_index, "evaluate": _evaluate, "mock-llm": _mock_llm}[args.command](args)
    except (SpecError, IndexFormatError, InvalidIndexError, ResumeMismatch, ValueError) as e:
        print(f"madoc {args.command}: {e}", file=sys.stderr)
        return 2


# --------------------------------------------------------------------------- commands


def _run(args: argparse.Namespace) -> int:
    from madoc.orchestration.executor import default_run_id, run

    spec = load_spec(args.spec)
    if args.retry_failed and not args.resume:
        raise SpecError("--retry-failed only makes sense with --resume")
    if args.dry_run:
        return _dry_run(spec)
    parts = build_parts(spec, with_references=True)
    run_id = args.run_id or spec.run_id
    if args.resume and not run_id:
        raise SpecError("--resume needs a run id (--run-id or run_id in the spec)")
    run_id = run_id or default_run_id(spec.config, parts.index)
    print(f"run {run_id} ({'resume' if args.resume else 'new'}), journal {spec.journal}", flush=True)
    spec.journal.parent.mkdir(parents=True, exist_ok=True)
    try:
        summary = run(parts.index, spec.config, parts.agents, parts.store, spec.journal, run_id=run_id,
                      resume=args.resume, retry_failed=args.retry_failed, counter=parts.counter,
                      policy=parts.policy, context_policy=parts.context_policy)
    except KeyboardInterrupt:
        print(f"\ninterrupted. Continue with:\n  madoc run {args.spec} --run-id {run_id} --resume", file=sys.stderr)
        return 130
    _print_summary(summary)
    if spec.export_dir is not None:
        out = _do_export(spec, run_id, None, parts.index, parts.references)
        print(f"exported to {out}")
    return 1 if summary.stopped else 0


def _dry_run(spec: RunSpec) -> int:
    from madoc.interop.index_check import validate_index
    from madoc.orchestration.executor import run
    from madoc.testing.fakes import FakeAgentsBundle

    index = load_index(spec.index)
    validate_index(index)
    counter = spec.counter.build() if spec.counter else None  # never construct the real agents here
    bundle = FakeAgentsBundle()
    config = dataclasses.replace(spec.config, retry_backoff_s=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        summary = run(index, config, bundle.agents(with_reducer=spec.reducer is not None), bundle.store,
                      Path(tmp) / "dry.sqlite", run_id="dry-run", counter=counter)
    print("DRY RUN (fake agents, nothing journaled): budgets, chunking and context limits are real")
    _print_summary(summary)
    return 0


def _export(args: argparse.Namespace) -> int:
    spec = load_spec(args.spec)
    index = load_index(spec.index)
    refs = None
    if spec.references is not None:
        from madoc.interop.index_files import load_references

        refs = load_references(spec.references)[1]
    out = _do_export(spec, args.run_id, args.out, index, refs)
    print(f"exported to {out}")
    return 0


def _do_export(spec: RunSpec, run_id: str, out: Path | None, index, references) -> Path:
    from madoc.orchestration.journal import RunJournal
    from madoc.orchestration.metrics import export_run

    if out is None:
        if spec.export_dir is None:
            raise SpecError("no --out given and the spec has no export_dir")
        out = spec.export_dir / run_id
    journal = RunJournal(spec.journal)
    try:
        export_run(journal, run_id, out, index=index, references=references)
    finally:
        journal.close()
    return out


def _check(args: argparse.Namespace) -> int:
    from madoc.testing import conformance as kit

    spec = load_spec(args.spec)
    parts = build_parts(spec, with_references=True, with_store=False)  # never touch the run's real store
    problems = check_index(parts.index)
    print(f"index {spec.index}: {'OK' if not problems else f'{len(problems)} PROBLEM(S)'}")
    for p in problems[:50]:
        print(f"  PROBLEM: {p}")
    if spec.config.context_owner == "agent":
        # Agents that own their context read the run's own data, so the kits' sample
        # repository cannot exercise them. Ask each agent to check itself instead.
        failed = bool(problems)
        for name, agent in (("writer", parts.agents.writer), ("worker", parts.agents.worker)):
            if agent is None or (spec.config.mode != "madoc_d" and name == "worker"):
                continue
            mode = getattr(agent, "mode", None)
            own = [f"mode {mode!r} differs from the run's mode {spec.config.mode!r}"] \
                if mode is not None and mode != spec.config.mode else []
            fn = getattr(agent, "self_check", None)
            own += list(fn(parts.index)) if callable(fn) else ["no self_check(index); run a small real run"]
            print(f"{name}: {'OK' if not own else f'{len(own)} PROBLEM(S)'}")
            for p in own[:50]:
                print(f"  PROBLEM: {p}")
            failed = failed or bool(own)
        return 1 if failed else 0
    reports = [kit.check_writer(parts.agents.writer, counter=parts.counter)]
    if parts.agents.worker is not None:
        reports.append(kit.check_worker(parts.agents.worker, counter=parts.counter))
    if parts.agents.reducer is not None:
        reports.append(kit.check_reducer(parts.agents.reducer, counter=parts.counter))
    if spec.store_check is not None:  # never the run's real store: the kit needs an empty target it writes to
        target = spec.store_check
        reports.append(kit.check_store(target.build, persistent=True))
    elif spec.store is not None:
        print("store: not checked (add [store].check_options pointing at an empty TEST collection)")
    if parts.policy is not None:
        reports.append(kit.check_scheduling_policy(parts.policy))
    if parts.context_policy is not None:
        reports.append(kit.check_context_policy(parts.context_policy))
    for r in reports:
        print(r)
    return 0 if not problems and all(r.ok for r in reports) else 1


def _check_index(args: argparse.Namespace) -> int:
    problems = check_index(load_index(args.index))
    print(f"{args.index}: {'OK' if not problems else f'{len(problems)} PROBLEM(S)'}")
    for p in problems:
        print(f"  {p}")
    return 1 if problems else 0


def _stub_index(args: argparse.Namespace) -> int:
    from madoc.interop.index_files import save_preprocess_result
    from madoc.preprocess.stub import build_repo_index

    res = build_repo_index(args.root, args.repo_id, include=tuple(args.include or ("**/*.py",)),
                           source_roots=tuple(args.source_root or ()))
    paths = save_preprocess_result(res, args.out)
    print(f"{len(res.index.files)} files, {len(res.index.components)} components "
          f"({len(res.index.eligible_components())} eligible) -> {paths['index']}, {paths['references']}")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    from madoc.skeletons.evaluate import evaluate, format_report

    report = evaluate(args.runs)
    print(format_report(report))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


def _mock_llm(args: argparse.Namespace) -> int:
    import time

    from madoc.testing.mock_llm import MockLLMServer

    server = MockLLMServer(port=args.port, context_chars=args.context_chars, delay_s=args.delay_s).start()
    print(f"mock LLM at {server.base_url} (Ctrl-C to stop)", flush=True)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.stop()
    return 0


def _print_summary(summary) -> None:
    d = dataclasses.asdict(summary)
    d["status_counts"] = {k: v for k, v in d["status_counts"].items() if v}
    d["by_kind"] = {k: {s: n for s, n in v.items() if n} for k, v in d["by_kind"].items() if any(v.values())}
    print(json.dumps(d, indent=2, sort_keys=True))


if __name__ == "__main__":
    sys.exit(main())
