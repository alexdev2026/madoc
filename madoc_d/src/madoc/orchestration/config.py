"""Run configuration. Fully implemented (it is a data contract, not logic)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from typing import Literal

Mode = Literal["madoc_d", "baseline_1", "baseline_2"]
FailurePolicyName = Literal["degrade", "block", "stop"]
ContextOwner = Literal["orchestrator", "agent"]


@dataclass(frozen=True)
class OrchestratorConfig:
    # What to run. All modes share targets, writer, budgets, executor and metrics.
    mode: Mode = "madoc_d"

    # Model budget (tokens). Match these to the model actually loaded in LM Studio / vLLM.
    context_window: int = 32_768
    prompt_overhead_tokens: int = 1_024  # system prompt + instructions + JSON schema
    worker_output_tokens: int = 4_096  # reserved for the worker's artifact
    writer_output_tokens: int = 1_024  # reserved for the docstring
    reducer_output_tokens: int = 2_048
    # Fraction of the worker's input budget that file/chunk source may use at plan
    # time; the rest is left for dependency context selected at dispatch time.
    worker_source_fraction: float = 0.5

    # Execution
    max_concurrency: int = 4  # = LM Studio "Max Concurrent Predictions" (default 4)
    max_attempts: int = 3  # per task, across transient + invalid-output errors
    retry_backoff_s: float = 1.0  # base for exponential backoff (tests set 0)

    # Failure handling (see docs/orchestrator_scope.md section "Failure policy")
    failure_policy: FailurePolicyName = "degrade"

    # Writer context selection (MADoc-D)
    writer_call_depth: int = 2  # include callee semantics up to this many hops

    # Baseline 2: also include the target's own file in full (see scope doc, open decision D3)
    baseline2_include_own_file: bool = True

    # Writer output validation
    max_docstring_chars: int = 4_000

    # Who builds the agents' prompts.
    #   "orchestrator": tiered, budgeted ContextItems (context.py); chunking,
    #                   passthrough contraction and the reducer apply.
    #   "agent":        the agents own context, chunking and reduction (the
    #                   teammates' agents, src/madoc_agents/team.py). Requests carry
    #                   the dependency ARTIFACTS the task may read; no file is
    #                   chunked or contracted; budgets are not enforced by the
    #                   orchestrator; a ContextOverflowError is CONTEXT_LIMIT at once
    #                   (shrinking a context the orchestrator did not build is
    #                   meaningless). Writers depend on the artifacts of the files in
    #                   their component's ``metadata["reads_files"]`` when present
    #                   (else on their own group's), and workers run only for files
    #                   some writer reads plus those files' prerequisites.
    context_owner: ContextOwner = "orchestrator"
    # Retry a worker whose artifact misses targets (until the last attempt). False
    # when the agent already re-asks for missing components itself.
    worker_retry_missing: bool = True

    @property
    def worker_input_budget(self) -> int:
        return self.context_window - self.prompt_overhead_tokens - self.worker_output_tokens

    @property
    def worker_source_budget(self) -> int:
        return int(self.worker_input_budget * self.worker_source_fraction)

    @property
    def writer_input_budget(self) -> int:
        return self.context_window - self.prompt_overhead_tokens - self.writer_output_tokens

    def config_hash(self) -> str:
        """Hash of everything that can change results. ``retry_backoff_s`` and
        ``max_concurrency`` are excluded: they change timing, not outputs, so a
        run may be resumed with different values."""
        d = dataclasses.asdict(self)
        d.pop("retry_backoff_s")
        d.pop("max_concurrency")
        blob = json.dumps(d, sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()
