"""SKELETON worker / writer / reducer over ``ChatClient``. They show the shape
the real agents need (prompt in, typed errors out, usage and describe()), with
deliberately plain prompts. The agent authors own the real prompts and the
``ComponentSemantics.data`` schema (open decision B6).

Run-spec usage (options are passed to the constructor):

    [agents.writer]
    factory = "madoc.skeletons.agents:SkeletonWriter"
    options = { base_url = "http://localhost:1234/v1", model = "MODEL-ID", max_tokens = 1024 }

``max_tokens`` should equal the config's ``writer_output_tokens`` /
``worker_output_tokens`` / ``reducer_output_tokens`` (it is recorded in describe()).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from madoc.contracts.agents import (
    AgentOutput,
    ComponentSemantics,
    ContextItem,
    DocstringResult,
    InvalidOutputError,
    ReduceRequest,
    SemanticArtifact,
    WorkerRequest,
    WriterRequest,
)
from madoc.skeletons.llm import ChatClient, _strip_fences

# Per-component record the skeleton worker asks for (placeholder for decision B6).
COMPONENT_FIELDS = ("summary", "parameters", "returns", "raises", "side_effects")


def render_context(items: Sequence[ContextItem]) -> str:
    """Context items as prompt sections, in the order selected (tier 0 first)."""
    return "\n\n".join(f"### {i.kind} [{i.ref}] (tier {i.tier})\n{i.text}" for i in items)


class _Agent:
    role = "agent"
    prompt_version = "skeleton-1"

    def __init__(self, *, base_url: str = "http://localhost:1234/v1", model: str = "local-model",
                 max_tokens: int = 1024, temperature: float = 0.0, seed: int | None = 0,
                 timeout_s: float = 300.0, api_key: str | None = None) -> None:
        self.client = ChatClient(base_url=base_url, model=model, api_key=api_key, timeout_s=timeout_s,
                                 temperature=temperature, seed=seed)
        self.max_tokens = max_tokens

    def describe(self) -> dict[str, Any]:
        return {"role": self.role, "implementation": "skeleton", "prompt_version": self.prompt_version,
                "max_tokens": self.max_tokens, **self.client.describe()}


class SkeletonWriter(_Agent):
    role = "writer"
    SYSTEM = ("You write Python docstrings. Reply with the docstring BODY only: no surrounding quotes, "
              "no code fences, no signature. First line: a one-sentence summary. Then, where they apply, "
              "Google-style Args:, Returns:, Raises: sections. Use only facts supported by the context.")

    def write(self, request: WriterRequest) -> AgentOutput[DocstringResult]:
        c = request.component
        missing = (f"\nNo analysis is available for these files (do not guess their behaviour): "
                   f"{', '.join(request.missing_dependencies)}" if request.missing_dependencies else "")
        user = (f"Write the docstring for the {c.kind} `{c.qualname}` (id {c.component_id}).{missing}\n\n"
                f"{render_context(request.context)}")
        res = self.client.chat([{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": user}],
                               max_tokens=self.max_tokens)
        if res.finish_reason == "length":
            raise InvalidOutputError(f"docstring hit max_tokens={self.max_tokens}")
        return AgentOutput(DocstringResult(request.component_id, _strip_fences(res.text)), res.usage)


class SkeletonWorker(_Agent):
    role = "worker"
    SYSTEM = ("You analyse Python source code. For the file (or file part) shown, state the file's purpose and, "
              "for EVERY listed target component, what it does. Use the dependency context for what imported "
              "code does. Answer in the requested JSON format only.")

    def __init__(self, *, max_tokens: int = 4096, **kw: Any) -> None:
        super().__init__(max_tokens=max_tokens, **kw)

    @staticmethod
    def schema(target_ids: Sequence[str]) -> dict[str, Any]:
        record = {"type": "object", "additionalProperties": False, "required": list(COMPONENT_FIELDS),
                  "properties": {k: {"type": "string"} for k in COMPONENT_FIELDS}}
        return {
            "type": "object", "additionalProperties": False,
            "required": ["purpose", "components", "uncertainties"],
            "properties": {
                "purpose": {"type": "string"},
                "components": {"type": "object", "additionalProperties": False, "required": list(target_ids),
                               "properties": {t: record for t in target_ids}},
                "uncertainties": {"type": "array", "items": {"type": "string"}},
            },
        }

    def analyze(self, request: WorkerRequest) -> AgentOutput[SemanticArtifact]:
        targets = list(request.target_component_ids)
        part = (f" This is part {request.chunk.index + 1} of {request.chunk.count} of the file; "
                f"explain only the targets listed." if request.chunk else "")
        missing = (f"\nAnalysis of these dependencies failed; mark what depends on them as uncertain: "
                   f"{', '.join(request.missing_dependencies)}" if request.missing_dependencies else "")
        listed = "\n".join(f"- {t}" for t in targets) or "- (none: describe the file's purpose only)"
        user = (f"File {request.file_id}.{part}{missing}\nTarget components:\n{listed}\n\n"
                f"{render_context(request.context)}")
        value, res = self.client.chat_json(
            [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": user}],
            max_tokens=self.max_tokens, json_schema=self.schema(targets), schema_name="semantic_artifact")
        if not isinstance(value, dict) or not isinstance(value.get("components"), dict):
            raise InvalidOutputError("artifact JSON must be an object with a 'components' object")
        comps = value["components"]
        unc = value.get("uncertainties") or []
        artifact = SemanticArtifact(
            file_id=request.file_id,
            purpose=str(value.get("purpose", "")),
            components=tuple(ComponentSemantics(t, dict(comps[t])) for t in targets
                             if isinstance(comps.get(t), dict)),
            uncertainties=tuple(str(u) for u in unc) if isinstance(unc, list) else (),
            partial=request.chunk is not None,
            chunk_index=request.chunk.index if request.chunk else None,
        )
        return AgentOutput(artifact, res.usage)  # missing targets are caught (and retried) by the executor


class SkeletonReducer(_Agent):
    role = "reducer"
    SYSTEM = ("Compress the given context notes about Python components into shorter notes. Keep every "
              "component id that matters and the facts a docstring writer needs. Plain text only.")

    def __init__(self, *, max_tokens: int = 2048, chars_per_token: float = 3.0, **kw: Any) -> None:
        super().__init__(max_tokens=max_tokens, **kw)
        self.chars_per_token = chars_per_token  # must match the run's token counter

    def reduce(self, request: ReduceRequest) -> AgentOutput[tuple[ContextItem, ...]]:
        # Model tokens are ~3.5-4 chars; the heuristic counter assumes 3, so ask for 80% to stay inside.
        limit = max(16, min(self.max_tokens, int(request.budget_tokens * 0.8)))
        user = (f"Compress to at most {limit} tokens. Notes for {request.target_ref}:\n\n"
                f"{render_context(request.items)}")
        res = self.client.chat([{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": user}],
                               max_tokens=limit)
        text = _strip_fences(res.text)
        if math.ceil(len(text) / self.chars_per_token) > request.budget_tokens:
            raise InvalidOutputError(f"reduced text exceeds {request.budget_tokens} tokens")
        return AgentOutput((ContextItem("reduced", request.target_ref, text, 1),), res.usage)
