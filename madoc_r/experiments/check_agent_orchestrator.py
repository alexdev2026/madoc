"""Check whether Qwen3.5-4B can run MADoc as a tool-using, event-driven agent.

Only Qwen is real. Workers and writers are simulated (orchestrator/simulation.py)
on itsdangerous's real plan, with all 72 of its components, so the check is
quick and needs no other model. Each scenario is also run with no model, where
the guardian does everything by the fixed rule, for comparison.

Scenarios:
- normal: 4 worker and 4 writer slots, a few failures.
- tight: 1 worker slot and 2 writer slots, so there are more choices.
- chaos: many failures, and a fifth of Qwen's replies are replaced by broken
  ones (bad JSON, unknown tools, wrong IDs, plain text, errors).

Needs only Qwen loaded. Run with:
uv run python -m experiments.check_agent_orchestrator
"""

import argparse
import json
import random
import sys
import time
from collections import Counter
from dataclasses import asdict
from typing import Any

from agents.calls import AgentCaller
from config.paths import DATA_DIR, DATABASE_PATH, PROJECT_ROOT
from llm.client import ModelClient, ModelError, ModelResponse, ToolCall
from llm.models import PROFILES, Role, check_models
from orchestrator.agent import Orchestrator, WakeRecord
from orchestrator.budget import MemoryBudget
from orchestrator.simulation import Faults, SimulatedExecutor
from orchestrator.tasks import build_plan
from preprocessing.discovery import FileRole
from preprocessing.metadata import FunctionComponent
from storage.database import AgentCall, Database

REPOSITORY = "itsdangerous"
SCENARIOS: dict[str, dict[str, Any]] = {
    "normal": {
        "worker_slots": 4,
        "writer_slots": 4,
        "faults": Faults(worker_missing=0.15, retry_missing=0.2, writer_error=0.05),
        "chaos": 0.0,
    },
    "tight": {
        "worker_slots": 1,
        "writer_slots": 2,
        "faults": Faults(worker_missing=0.15, retry_missing=0.2, writer_error=0.05),
        "chaos": 0.0,
    },
    "chaos": {
        "worker_slots": 4,
        "writer_slots": 4,
        "faults": Faults(worker_missing=0.5, retry_missing=0.3, worker_error=0.2, writer_error=0.3),
        "chaos": 0.2,
    },
}


class RecordingClient:
    """Passes requests to LM Studio, keeps every exchange, and can break replies."""

    def __init__(self, client: ModelClient, chaos: float, seed: int) -> None:
        self.client = client
        self.chaos = chaos
        self.random = random.Random(seed)
        self.exchanges: list[dict[str, Any]] = []
        self.broken = Counter()

    def generate(self, messages, settings) -> ModelResponse:
        response = self.client.generate(messages, settings)
        if self.random.random() < self.chaos:
            kind = self.random.choice(
                ["bad_json", "unknown_tool", "wrong_id", "text", "wait_now", "error"]
            )
            self.broken[kind] += 1
            if kind == "error":
                raise ModelError("injected: no response")
            calls = {
                "bad_json": (ToolCall("x1", "start_workers", '{"starts": [{"task": "W'),),
                "unknown_tool": (ToolCall("x1", "run_everything", "{}"),),
                "wrong_id": (
                    ToolCall(
                        "x1", "start_workers", '{"starts": [{"task": "W99", "part_size": 12}]}'
                    ),
                ),
                "text": (),
                "wait_now": (ToolCall("x1", "wait", "{}"),),
            }[kind]
            text = "I will start the most important task." if kind == "text" else ""
            response = ModelResponse(
                text, "stop", response.input_tokens, response.output_tokens, 0,
                response.seconds, calls,
            )
        self.exchanges.append(
            {
                "messages": messages[-1:] if len(messages) > 2 else messages[1:],
                "reply": response.text,
                "tool_calls": [asdict(item) for item in response.tool_calls],
                "seconds": round(response.seconds, 2),
            }
        )
        return response


def load_plan():
    with Database(DATABASE_PATH) as database:
        components = [
            item
            for file_id in database.get_file_ids(REPOSITORY, FileRole.SOURCE)
            for item in database.get_metadata(file_id).components
            if not (isinstance(item, FunctionComponent) and item.is_overload)
        ]
        return build_plan(database, components, PROFILES[Role.WORKER])


def run_scenario(plan, name: str, settings: dict[str, Any], client, seed: int) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for mode in ("qwen", "guardian only"):
        executor = SimulatedExecutor(plan, settings["faults"], seed=seed)
        wakes: list[WakeRecord] = []
        calls: list[AgentCall] = []
        recording = None
        caller = None
        if mode == "qwen":
            recording = RecordingClient(client, settings["chaos"], seed)
            caller = AgentCaller(recording, MemoryBudget())  # type: ignore[arg-type]
        orchestrator = Orchestrator(
            plan,
            executor,
            caller,
            worker_slots=settings["worker_slots"],
            writer_slots=settings["writer_slots"],
            on_calls=calls.extend,
            on_wake=wakes.append,
            report=lambda line: print(f"  [{name}/{mode}] {line}", flush=True),
        )
        started = time.monotonic()
        state = orchestrator.run()
        results[mode] = {
            "finished": state.all_done(),
            "finished_writers": len(state.finished_writers),
            "writers_without_docstring": sorted(state.writers_without_docstring),
            "files_with_missing": len(state.files_with_missing),
            "files_without_record": len(state.files_without_record),
            "simulated_minutes": executor.clock / 60,
            "real_seconds": time.monotonic() - started,
            "starts": dict(executor.started),
            "wakes": [asdict(item) | {"source": item.source} for item in wakes],
            "calls": [asdict(item) for item in calls],
            "broken_replies": dict(recording.broken) if recording else {},
            "exchanges": recording.exchanges if recording else [],
        }
    return results


def summarize(data: dict[str, Any]) -> dict[str, Any]:
    wakes = data["wakes"]
    corrections = Counter()
    for wake in wakes:
        for item in wake["corrections"]:
            corrections["decided a problem" if item.startswith("decided") else
                        "started a worker" if item.startswith("started W") else
                        "started a writer"] += 1
    reasons = Counter(
        reason.split(":", 1)[0] + ": " + _kind(reason) for w in wakes for reason in w["invalid_calls"]
    )
    return {
        "finished": data["finished"],
        "docstrings": data["finished_writers"] - len(data["writers_without_docstring"]),
        "wakes": len(wakes),
        "model_calls": len(data["calls"]),
        "model_seconds": sum(c["seconds"] or 0 for c in data["calls"]),
        "turns_per_wake": sum(w["turns"] for w in wakes) / max(len(wakes), 1),
        "tool_calls": sum(len(w["tool_calls"]) for w in wakes),
        "invalid_calls": sum(len(w["invalid_calls"]) for w in wakes),
        "invalid_reasons": dict(reasons.most_common(8)),
        "replies_without_tools": sum(w["replies_without_tools"] for w in wakes),
        "model_errors": sum(1 for w in wakes if w["model_error"]),
        "reminded": sum(1 for w in wakes if w["reminded"]),
        "wakes_by_source": dict(Counter(w["source"] for w in wakes)),
        "corrections": dict(corrections),
        "tools_used": dict(Counter(c["name"] for w in wakes for c in w["tool_calls"])),
        "simulated_minutes": data["simulated_minutes"],
        "files_with_missing": data["files_with_missing"],
        "files_without_record": data["files_without_record"],
    }


def _kind(reason: str) -> str:
    """Group invalid calls by what was wrong, without the IDs."""
    text = reason.split(":", 1)[1].strip() if ":" in reason else reason
    for key in (
        "not valid JSON", "no tool called", "not a worker task ID", "not a writer task ID",
        "already running", "already finished", "is not ready", "no worker slot",
        "no writer slot", "part size", "not an open problem", "must be",
    ):
        if key in text:
            return key
    return text[:60]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenarios", default=",".join(SCENARIOS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    client = ModelClient(timeout=600)
    problems = check_models(client, [PROFILES[Role.ORCHESTRATOR]], probe=True)
    if problems:
        print("Stopped: " + "; ".join(problems), file=sys.stderr)
        return 1
    plan = load_plan()
    print(f"{len(plan.workers)} worker tasks, {len(plan.writers)} writer tasks", flush=True)

    folder = DATA_DIR / "results" / "agent_orchestrator_check_itsdangerous"
    folder.mkdir(parents=True, exist_ok=True)
    summaries: dict[str, dict[str, Any]] = {}
    for name in args.scenarios.split(","):
        print(f"Scenario {name}", flush=True)
        results = run_scenario(plan, name, SCENARIOS[name], client, args.seed)
        (folder / f"{name}.json").write_text(json.dumps(results, indent=1, default=str))
        summaries[name] = {mode: summarize(data) for mode, data in results.items()}
        summaries[name]["broken_replies"] = results["qwen"]["broken_replies"]
        print(json.dumps(summaries[name], indent=1), flush=True)
    (folder / "summary.json").write_text(json.dumps(summaries, indent=1))
    print(f"Wrote {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
