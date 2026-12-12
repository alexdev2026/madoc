# MADoc

Multi-agent repository-level docstring generation (EECS course project).
This package currently contains the deterministic orchestrator (MADoc-D)
scaffold: shared contracts, a stub preprocessor, fake agents, fixtures and a
specification test suite.

- Spec: [`docs/orchestrator_scope.md`](docs/orchestrator_scope.md)
- Plugging in preprocessing, agents, store, MADoc-R, evaluation: [`docs/integration.md`](docs/integration.md)
- Implementation notes for Claude Code: [`CLAUDE.md`](CLAUDE.md)

```
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
madoc run examples/fake_madoc_d.toml --dry-run
```

Runtime target: an OpenAI-compatible server — LM Studio locally (`lms server start`),
LM Studio headless (`llmster`) or vLLM on GPU hosts.

`tests/fixtures/repos/itsdangerous` is vendored from pallets/itsdangerous at
commit 672971d (BSD-3-Clause, see its LICENSE.txt).
