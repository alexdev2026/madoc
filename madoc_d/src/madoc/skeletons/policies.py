"""SKELETON MADoc-R policies. Any of them in a madoc_d run labels it "madoc_r".

* ``WritersFirstScheduler``: deterministic; starts READY writers before
  workers, so a run cut short by a GPU session still leaves finished docstrings.
* ``TierCapContextPolicy``: deterministic; keeps tiers <= ``max_tier``, adding
  items greedily one by one (no all-or-nothing tier 1, so no reducer).
* ``LLMScheduler``: asks a model which READY tasks to start (structured output
  restricted to the ready ids). It shows the shape of an LLM policy: name,
  describe(), ``usage`` for its own calls, errors left to the guard.
  NOTE: scheduling runs on the executor's main thread, so every LLM decision
  pauses dispatching. It only calls the model when there is a real choice.

    [policy.scheduling]
    factory = "madoc.skeletons.policies:LLMScheduler"
    options = { base_url = "http://localhost:1234/v1", model = "MODEL-ID" }
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from madoc.contracts.agents import ContextItem, Usage
from madoc.contracts.tokens import HeuristicTokenCounter, TokenCounter
from madoc.orchestration.plan import Task, TaskKind
from madoc.orchestration.policy import StateView
from madoc.skeletons.llm import ChatClient


class WritersFirstScheduler:
    name = "writers-first"

    def select(self, ready: Sequence[Task], slots: int, view: StateView) -> list[str]:
        ordered = sorted(ready, key=lambda t: t.kind is not TaskKind.WRITER)  # stable: keeps priority order
        return [t.task_id for t in ordered[:slots]]

    def describe(self) -> dict[str, Any]:
        return {"implementation": "skeleton", "rule": "READY writers before workers, else priority order"}


class TierCapContextPolicy:
    name = "tier-cap"

    def __init__(self, max_tier: int = 2, chars_per_token: float = 3.0) -> None:
        self.max_tier = max_tier
        self.counter: TokenCounter = HeuristicTokenCounter(chars_per_token)  # must match the run's counter

    def select(self, task: Task, candidates: Sequence[ContextItem], budget_tokens: int) -> list[ContextItem]:
        chosen = [c for c in candidates if c.tier == 0]
        used = sum(self.counter.count(c.text) for c in chosen)
        for c in sorted((c for c in candidates if 0 < c.tier <= self.max_tier), key=lambda c: c.tier):
            n = self.counter.count(c.text)
            if used + n <= budget_tokens:
                chosen.append(c)
                used += n
        return chosen  # if tier 0 alone is over budget this is invalid -> the guard falls back

    def describe(self) -> dict[str, Any]:
        return {"implementation": "skeleton", "max_tier": self.max_tier}


class LLMScheduler:
    name = "llm-scheduler"
    SYSTEM = ("You schedule tasks for a documentation pipeline. Workers analyse files; writers write one "
              "docstring each and benefit from finished worker analyses. Pick which ready tasks to start now. "
              "Answer in the requested JSON format only.")

    def __init__(self, *, base_url: str = "http://localhost:1234/v1", model: str = "local-model",
                 max_listed: int = 40, max_tokens: int = 512, timeout_s: float = 60.0,
                 temperature: float = 0.0, api_key: str | None = None) -> None:
        self.client = ChatClient(base_url=base_url, model=model, api_key=api_key, timeout_s=timeout_s,
                                 temperature=temperature)
        self.max_listed, self.max_tokens = max_listed, max_tokens

    @property
    def usage(self) -> Usage:
        return self.client.total_usage

    def describe(self) -> dict[str, Any]:
        return {"implementation": "skeleton", "max_listed": self.max_listed, "max_tokens": self.max_tokens,
                **self.client.describe()}

    def select(self, ready: Sequence[Task], slots: int, view: StateView) -> list[str]:
        if len(ready) <= slots:  # no real choice: don't spend a call
            return [t.task_id for t in ready]
        listed = list(ready[:self.max_listed])
        ids = [t.task_id for t in listed]
        counts = {s.value: n for s, n in view.counts().items() if n}
        lines = "\n".join(f"{i}. {t.task_id} (kind={t.kind.value}, group={t.group_index})"
                          for i, t in enumerate(listed))
        user = (f"Free slots: {slots}. Task counts: {counts}.\nReady tasks (deterministic priority order):\n"
                f"{lines}\nChoose between 1 and {slots} task ids.")
        schema = {"type": "object", "additionalProperties": False, "required": ["task_ids"],
                  "properties": {"task_ids": {"type": "array", "items": {"enum": ids},
                                              "minItems": 1, "maxItems": slots}}}
        value, _ = self.client.chat_json([{"role": "system", "content": self.SYSTEM},
                                          {"role": "user", "content": user}],
                                         max_tokens=self.max_tokens, json_schema=schema, schema_name="schedule")
        return list(value["task_ids"])  # anything invalid is caught by the guard
