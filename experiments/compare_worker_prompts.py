"""Compare the worker prompts on files that contain no evaluation components.

Run with: uv run python -m experiments.compare_worker_prompts

Workers write no docstrings, so there is nothing to compare them with. Their
artifacts are scored against facts from the code instead: how many components
they explain, whether the parameters and explicitly raised exceptions are all
there, and whether `returns` is filled in exactly when a value is returned.
Read some artifacts as well. These scores cannot show whether an explanation
is right.
"""

import argparse
import hashlib
import json
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agents.calls import AgentCaller
from agents.schemas import StoredFileArtifact
from agents.worker import analyse_file
from config.paths import DATA_DIR, DATABASE_PATH
from experiments.targets import DATASET, DEVELOPMENT_REPOSITORY, get_evaluation
from experiments.worker_prompt_candidates import PROMPTS
from graph.dependency_graph import build_graph
from llm.client import ModelClient
from llm.models import GEMMA, Role, check_models
from orchestrator.budget import MemoryBudget
from preprocessing.discovery import FileRole
from preprocessing.metadata import FunctionComponent, ParameterKind
from storage.database import Database, StoredArtifact

# The chosen files are saved, so that later changes cannot move any of them.
DEVELOPMENT_FILE = Path(__file__).with_name("worker_development_files.json")
FILES_PER_REPOSITORY = 4


def choose_files(database: Database) -> dict[str, list[str]]:
    """All source files of the development repository, and a few from each
    dataset repository that contain no evaluation components.

    From each repository: one that has to be split, one with several
    dependencies, and others with at least two components. The order looks
    random, but is always the same.
    """
    evaluation = {
        component.component_id
        for components in get_evaluation(database).values()
        for component in components
    }
    chosen = {
        DEVELOPMENT_REPOSITORY: [
            file_id
            for file_id in database.get_file_ids(DEVELOPMENT_REPOSITORY, FileRole.SOURCE)
            if database.get_metadata(file_id).components
        ]
    }
    for repository_id in DATASET:
        candidates = []
        for file_id in database.get_file_ids(repository_id, FileRole.SOURCE):
            metadata = database.get_metadata(file_id)
            ids = [component.component_id for component in metadata.components]
            if len(ids) >= 2 and not evaluation.intersection(ids):
                candidates.append(metadata)
        if not candidates:
            continue
        candidates.sort(key=lambda item: hashlib.sha256(item.file_id.encode()).hexdigest())
        picks = []
        for test in (
            lambda m: len(m.components) > 12,
            lambda m: len(m.dependencies) >= 3,
            lambda m: True,
            lambda m: True,
        ):
            pick = next((m for m in candidates if m not in picks and test(m)), None)
            if pick is not None:
                picks.append(pick)
        chosen[repository_id] = sorted(item.file_id for item in picks[:FILES_PER_REPOSITORY])
    return chosen


def load_files(database: Database) -> list[str]:
    if not DEVELOPMENT_FILE.exists():
        chosen = choose_files(database)
        DEVELOPMENT_FILE.write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    chosen = json.loads(DEVELOPMENT_FILE.read_text(encoding="utf-8"))
    return [file_id for file_ids in chosen.values() for file_id in file_ids]


def run_workers(
    database: Database,
    run_id: str,
    file_ids: list[str],
    caller: AgentCaller,
    prompt: str,
) -> None:
    """Explain each file after the files it depends on, saving as it goes.

    Only dependencies within `file_ids` are waited for. Files in a cycle are
    explained one after another, in the same task.
    """
    chosen = set(file_ids)
    dependencies = {
        file_id: [d for d in database.get_dependencies(file_id) if d.file_id in chosen]
        for file_id in file_ids
    }
    graph = build_graph(file_ids, dependencies)
    saved = database.get_artifacts(run_id)
    artifacts = {
        file_id: StoredFileArtifact.model_validate(item.artifact)
        for file_id, item in saved.items()
        if item.artifact is not None
    }
    sources = {file_id: database.get_cleaned_source(file_id) for file_id in file_ids}
    metadata = {file_id: database.get_metadata(file_id) for file_id in file_ids}

    def run_group(group_files):
        results = []
        for file_id in group_files:
            if file_id in saved:
                continue
            log = []
            result = analyse_file(
                caller, prompt, sources[file_id], metadata[file_id], artifacts, log
            )
            artifacts[file_id] = result.artifact  # For later files in a cycle.
            results.append((file_id, result, log))
        return results

    levels = sorted({group.level for group in graph.groups})
    with ThreadPoolExecutor(GEMMA.parallel) as executor:
        for level in levels:
            groups = [g for g in graph.groups if g.level == level]
            futures = [executor.submit(run_group, group.file_ids) for group in groups]
            for future in as_completed(futures):
                for file_id, result, log in future.result():
                    for call in log:
                        database.save_agent_call(run_id, call)
                    database.save_artifact(
                        run_id,
                        StoredArtifact(
                            file_id=file_id,
                            artifact=result.artifact.model_dump(),
                            error="; ".join(result.errors) or None,
                            chunks=result.chunks,
                        ),
                    )
                    print(
                        f"  {file_id}: {len(result.artifact.components)} explained, "
                        f"{len(result.artifact.missing)} missing, {result.chunks} part(s)",
                        flush=True,
                    )


def score_run(database: Database, run_id: str, file_ids: Iterable[str]) -> dict[str, float]:
    """Check the artifacts against facts from the code."""
    artifacts = database.get_artifacts(run_id)
    calls = database.get_agent_calls(run_id)
    counts = dict.fromkeys(
        [
            "components", "explained", "parameters", "parameters_found",
            "parameters_written", "parameters_real", "exceptions",
            "exceptions_found", "returning", "returns_written",
            "not_returning", "returns_left_empty", "uncertainties",
        ],
        0,
    )
    for file_id in file_ids:
        stored = artifacts.get(file_id)
        artifact = (
            StoredFileArtifact.model_validate(stored.artifact)
            if stored is not None and stored.artifact is not None
            else None
        )
        for component in database.get_metadata(file_id).components:
            if isinstance(component, FunctionComponent) and component.is_overload:
                continue  # Typing stubs are not explained (agents/worker.py).
            counts["components"] += 1
            explained = artifact.component(component.component_id) if artifact else None
            if explained is None:
                continue
            counts["explained"] += 1
            counts["uncertainties"] += len(explained.uncertainties)
            if not isinstance(component, FunctionComponent):
                continue
            real = {
                p.name for p in component.parameters if not p.is_receiver
            }
            written = {p.name.strip().lstrip("*") for p in explained.parameters}
            written -= {"self", "cls"}
            counts["parameters"] += len(real)
            counts["parameters_found"] += len(real & written)
            counts["parameters_written"] += len(written)
            counts["parameters_real"] += len(written & real)
            raised = {
                r.exception.rsplit(".", 1)[-1].lower()
                for r in component.raises
                if r.exception and not r.is_reraise
            }
            found = {e.type.rsplit(".", 1)[-1].strip().lower() for e in explained.exceptions}
            counts["exceptions"] += len(raised)
            counts["exceptions_found"] += len(raised & found)
            has_returns = bool(explained.returns.strip()) and explained.returns.strip().lower() not in {"none", "none."}
            if component.returns_value or component.yields:
                counts["returning"] += 1
                counts["returns_written"] += has_returns
            elif component.name != "__init__":
                counts["not_returning"] += 1
                counts["returns_left_empty"] += not has_returns

    def ratio(a, b):
        return round(counts[a] / counts[b], 3) if counts[b] else None

    output_tokens = sum(call.output_tokens or 0 for call in calls)
    return {
        "files": len(list(artifacts)),
        "components": counts["components"],
        "coverage": ratio("explained", "components"),
        "parameter_recall": ratio("parameters_found", "parameters"),
        "parameter_precision": ratio("parameters_real", "parameters_written"),
        "exception_recall": ratio("exceptions_found", "exceptions"),
        "returns_when_returning": ratio("returns_written", "returning"),
        "no_returns_when_not_returning": ratio("returns_left_empty", "not_returning"),
        "uncertainties_per_component": ratio("uncertainties", "explained"),
        "calls": len(calls),
        "failed_calls": sum(
            1 for c in calls if c.error or c.finish_reason == "length"
        ),
        "files_with_errors": sum(1 for a in artifacts.values() if a.error),
        "input_tokens": sum(call.input_tokens or 0 for call in calls),
        "output_tokens": output_tokens,
        "output_tokens_per_component": round(output_tokens / max(counts["explained"], 1), 1),
        "model_seconds": round(sum(call.seconds or 0 for call in calls), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prompts", default=",".join(PROMPTS))
    parser.add_argument("--score-only", action="store_true")
    # Runs are kept, so a repeat after a code change needs its own name.
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    client = ModelClient(timeout=3600)
    caller = AgentCaller(client, MemoryBudget())
    results = {}
    with Database(DATABASE_PATH) as database:
        file_ids = load_files(database)
        if not args.score_only:
            problems = check_models(client, [GEMMA], probe=True)
            if problems:
                raise SystemExit("\n".join(problems))
        for name in args.prompts.split(","):
            run_id = f"worker_prompt_{name}_{GEMMA.identifier}{args.suffix}"
            if not args.score_only:
                database.create_run(
                    run_id,
                    "worker_prompt",
                    {
                        "prompt": PROMPTS[name],
                        "model": client.get_model_details(
                            GEMMA.identifier, context_length=GEMMA.context_length
                        ),
                        "role": str(Role.WORKER),
                    },
                )
                print(f"{run_id}: {len(file_ids)} files", flush=True)
                run_workers(database, run_id, file_ids, caller, PROMPTS[name])
            results[name + args.suffix] = score_run(database, run_id, file_ids)
            print(json.dumps({name + args.suffix: results[name + args.suffix]}), flush=True)

    path = DATA_DIR / "results" / f"worker_prompts_{GEMMA.identifier}{args.suffix}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
