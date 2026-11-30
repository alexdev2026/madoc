"""Baseline 1: the writer only sees the component's own cleaned source."""

from collections.abc import Callable, Iterable, Mapping

from evaluation.report import ScoredDocstring, score_docstring
from experiments.generation import PARALLEL_REQUESTS, Request, generate_docstrings
from experiments.targets import AnyComponent, is_english
from llm.client import ModelClient, ModelSettings
from storage.database import Database
from writer.messages import create_messages

CONFIGURATION = "baseline_1"


def run_baseline_1(
    database: Database,
    run_id: str,
    components: Iterable[AnyComponent],
    system_prompt: str,
    client: ModelClient,
    settings: ModelSettings,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
) -> None:
    """Start or continue a run."""
    database.create_run(
        run_id,
        CONFIGURATION,
        {
            "model": client.get_model_details(settings.model),
            "settings": settings.to_dict(),
            "parallel_requests": PARALLEL_REQUESTS,
            "system_prompt": system_prompt,
        },
    )
    requests = [
        Request(
            component.component_id,
            create_messages(
                system_prompt,
                component,
                database.get_component_source(component.component_id),
            ),
        )
        for component in components
    ]
    generate_docstrings(database, run_id, requests, client, settings, on_progress)


def score_run(
    database: Database, run_id: str, components: Mapping[str, list[AnyComponent]]
) -> dict[str, list[ScoredDocstring]]:
    """Score a run by repository. Anything that is missing counts as a failure."""
    results = database.get_docstrings(run_id)
    scored = {}
    for repository_id, items in components.items():
        scored[repository_id] = []
        for component in items:
            result = results.get(component.component_id)
            file_id = component.component_id.rpartition("::")[0]
            scored[repository_id].append(
                score_docstring(
                    component,
                    result.docstring if result else None,
                    database.get_cleaned_source(file_id),
                    compare=is_english(component),
                )
            )
    return scored
