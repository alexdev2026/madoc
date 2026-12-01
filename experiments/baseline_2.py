"""Baseline 2: the writer also sees every file that the component's file needs.

This includes indirect dependencies, but not the rest of the component's own
file. Nothing is shortened. A request that is too long fails, and counts as a
failure.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable

from experiments.generation import Request, generate_docstrings
from experiments.targets import AnyComponent
from llm.client import ModelClient, ModelSettings
from storage.database import Database
from writer.messages import create_messages

CONFIGURATION = "baseline_2"
# Requests that run at the same time share the model's context, so several long
# ones might not fit. Running one at a time also lets LM Studio reuse its work
# on a context that the next request has too.
PARALLEL_REQUESTS = 1


def run_baseline_2(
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
    groups = group_by_dependencies(database, components)
    total = sum(len(items) for items in groups.values())
    finished = 0

    def on_group_progress(done: int, _: int) -> None:
        on_progress(finished + done, total)

    # All of the messages together would use a lot of memory, so only create
    # those that share a context at the same time.
    for dependencies, items in sorted(groups.items()):
        context = create_context(database, dependencies)
        requests = [
            Request(
                component.component_id,
                create_messages(
                    system_prompt,
                    component,
                    database.get_component_source(component.component_id),
                    context,
                ),
            )
            for component in items
        ]
        finished += generate_docstrings(
            database,
            run_id,
            requests,
            client,
            settings,
            on_group_progress,
            parallel=PARALLEL_REQUESTS,
        )


def group_by_dependencies(
    database: Database, components: Iterable[AnyComponent]
) -> dict[tuple[str, ...], list[AnyComponent]]:
    """Group components whose files have exactly the same dependencies.

    Each key has the IDs of these files, including indirect dependencies.
    """
    by_file = defaultdict(list)
    for component in components:
        by_file[component.component_id.rpartition("::")[0]].append(component)
    groups = defaultdict(list)
    for file_id, items in by_file.items():
        groups[tuple(database.get_all_dependencies(file_id))].extend(items)
    return dict(groups)


def create_context(database: Database, file_ids: Iterable[str]) -> str | None:
    """Join the full cleaned source of some files. Return None without any."""
    files = [
        f'<file path="{file_id.partition("::")[2]}">\n'
        f"{database.get_cleaned_source(file_id).rstrip()}\n</file>"
        for file_id in file_ids
    ]
    return "\n\n".join(files) or None
