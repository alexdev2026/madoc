# MADoc — deterministic orchestrator (MADoc-D)

Read `docs/orchestrator_scope.md` first. It is the spec; the module docstrings
under `src/madoc/orchestration/` are the detailed behaviour contract.

## Task
Implement every function/method that currently raises `NotImplementedError`
in `src/madoc/orchestration/` so the full test suite passes. Follow the order in
section 14 of the scope doc (plan -> chunking -> core -> validation/policy ->
context -> journal -> executor -> metrics). Run the matching test file after each step.

## Setup
    python -m venv .venv && source .venv/bin/activate
    pip install -e ".[dev]"
    pytest                     # starts at: 13 passed, everything else NotImplementedError

## Rules
- Do NOT change files under `src/madoc/contracts/`, `orchestration/config.py`,
  `orchestration/render.py`, `testing/`, `preprocess/stub.py` or `tests/` to make
  tests pass. If a test seems to contradict the scope doc or a docstring, stop and
  report it instead of editing the test. (The suite has been verified satisfiable
  against a reference implementation.)
- The orchestrator is standard-library only. No new runtime dependencies.
- Determinism matters: sort by stable IDs; never iterate a set/dict unsorted where
  order can leak into plans, contexts, priorities or outputs.
- State changes happen only on the executor's main thread; agent calls, context
  selection, context-policy calls and reducer calls run in the thread pool.
- Never swallow `BaseException`s that are not `Exception`s (crash simulation relies on it).
- Golden data (`tests/fixtures/golden/itsdangerous_plan.json`) is produced by
  `python -I tests/fixtures/golden/make_golden.py` with networkx as an independent
  oracle. Never regenerate it to make a failing test pass.
- Keep it simple: this is the robust baseline, not a framework.

## Layout
    src/madoc/contracts/      data contracts shared with teammates (done)
    src/madoc/orchestration/  MADoc-D (implement here)
    src/madoc/preprocess/     stub preprocessor for tests (done, replaceable)
    src/madoc/testing/        fake agents + synthetic index builders (done)
    tests/                    spec tests; fixtures/repos has vendored itsdangerous + synthetic repos
