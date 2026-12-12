# MADoc — deterministic orchestrator (MADoc-D)

Read `docs/orchestrator_scope.md` first. It is the spec; the module docstrings
under `src/madoc/orchestration/` are the detailed behaviour contract.

## Task
Implement every function/method that currently raises `NotImplementedError`
in `src/madoc/orchestration/` so the full test suite passes. Follow the order in
section 14 of the scope doc (plan -> chunking -> core -> validation/policy ->
context -> journal -> executor -> metrics). Run the matching test file after each step.

## Setup
    python3.11 -m venv .venv && source .venv/bin/activate   # Python >= 3.11 (macOS python3 is 3.9)
    pip install -e ".[dev]"
    pytest                     # all green
    madoc --help               # run / export / check / check-index / stub-index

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
    src/madoc/orchestration/  MADoc-D (implemented)
    src/madoc/interop/        index.json/references.json files + RepoIndex contract checker
    src/madoc/runspec.py      TOML run specs: components named as module:attr
    src/madoc/cli.py          `madoc` command
    src/madoc/testing/conformance.py  conformance kits teammates run on their components
    docs/integration.md       how each teammate's component plugs in
    docs/review_notes.md      review findings, deviations, open decisions
    examples/                 runnable fake-agent and skeleton specs + a template for real agents
    src/madoc/skeletons/      STAND-INS for teammates' parts (LLM client, agents, store, policies, evaluation)
    src/madoc/testing/mock_llm.py  mock OpenAI-compatible server (`madoc mock-llm`)
    src/madoc/preprocess/     stub preprocessor for tests (done, replaceable)
    src/madoc/testing/        fake agents + synthetic index builders (done)
    tests/                    spec tests; fixtures/repos has vendored itsdangerous + synthetic repos
