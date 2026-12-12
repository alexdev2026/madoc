"""Orchestrator-level exceptions (agent errors live in madoc.contracts.agents)."""

from __future__ import annotations

from madoc.contracts.agents import AgentError


class ContextLimitReached(AgentError):
    """Required context cannot fit the budget even after selection/reduction.
    Terminal status CONTEXT_LIMIT. Never silently truncate instead."""


class IllegalTransition(Exception):
    """A caller (executor or a MADoc-R policy) tried a state change the plan forbids."""


class ResumeMismatch(Exception):
    """Resume requested but the run does not exist or its plan hash differs."""


class PlanError(Exception):
    """The repo index is internally inconsistent (e.g. dependency on unknown file_id)."""
