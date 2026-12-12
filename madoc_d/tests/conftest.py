from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import pytest

from madoc.contracts.repo import PreprocessResult, RepoIndex
from madoc.contracts.tokens import HeuristicTokenCounter
from madoc.orchestration.config import OrchestratorConfig
from madoc.preprocess.stub import build_repo_index

FIXTURES = Path(__file__).parent / "fixtures"
REPOS = FIXTURES / "repos"


@lru_cache(maxsize=None)
def _load(name: str) -> PreprocessResult:
    if name == "itsdangerous":
        return build_repo_index(REPOS / name, name, include=("src/**/*.py",), source_roots=("src",))
    return build_repo_index(REPOS / name, name, source_roots=())


@pytest.fixture
def repo() -> Callable[[str], RepoIndex]:
    """repo("demo") -> RepoIndex built by the stub preprocessor (cached)."""
    return lambda name: _load(name).index


@pytest.fixture
def references() -> Callable[[str], dict[str, str]]:
    return lambda name: dict(_load(name).references)


@pytest.fixture
def golden() -> dict:
    return json.loads((FIXTURES / "golden" / "itsdangerous_plan.json").read_text())


@pytest.fixture
def counter() -> HeuristicTokenCounter:
    return HeuristicTokenCounter(3.0)


@pytest.fixture
def cfg() -> Callable[..., OrchestratorConfig]:
    """cfg(**overrides): test defaults are no backoff and max_concurrency=1
    (deterministic ordering) unless overridden."""

    def make(**kw) -> OrchestratorConfig:
        base = OrchestratorConfig(retry_backoff_s=0.0, max_concurrency=1)
        return dataclasses.replace(base, **kw)

    return make


@pytest.fixture
def journal_path(tmp_path: Path) -> Path:
    return tmp_path / "journal.sqlite"
