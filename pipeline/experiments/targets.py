"""Choose the components to generate docstrings for."""

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from preprocessing.discovery import FileRole
from preprocessing.metadata import (
    ClassComponent,
    ComponentKind,
    FunctionComponent,
)
from storage.database import Database

DATASET = ("code2flow", "MemGPT", "ChatDev", "MetaGPT", "autogen")
# This repository is not in the dataset, so it can all be used to choose a prompt.
DEVELOPMENT_REPOSITORY = "itsdangerous"
# How many components of each kind to take from each repository in the dataset.
DEVELOPMENT_COUNTS = {
    ComponentKind.CLASS: 3,
    ComponentKind.FUNCTION: 3,
    ComponentKind.METHOD: 4,
}
# The chosen IDs. They are saved so that changes to the code or dataset cannot
# move any of them into the evaluation.
DEVELOPMENT_FILE = Path(__file__).with_name("development_components.json")
# Chinese, Japanese and Korean characters.
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")

type AnyComponent = ClassComponent | FunctionComponent


def find_documented(database: Database, repository_id: str) -> list[AnyComponent]:
    """Return the source components that have an original docstring."""
    components = []
    for file_id in database.get_file_ids(repository_id, FileRole.SOURCE):
        for component in database.get_metadata(file_id).components:
            is_stub = isinstance(component, FunctionComponent) and component.is_overload
            if component.docstring and component.docstring.strip() and not is_stub:
                components.append(component)
    return components


def is_english(component: AnyComponent) -> bool:
    """Check if the original docstring can be compared with an English one."""
    return not CJK.search(component.docstring or "")


def get_development(database: Database) -> dict[str, list[AnyComponent]]:
    """Return the saved components that are only used to choose a prompt."""
    return {
        repository_id: [database.get_component(item) for item in component_ids]
        for repository_id, component_ids in _load_development_ids().items()
    }


def get_evaluation(database: Database) -> dict[str, list[AnyComponent]]:
    """Return every documented component that was not used to choose a prompt."""
    development = {
        component_id
        for component_ids in _load_development_ids().values()
        for component_id in component_ids
    }
    return {
        repository_id: [
            component
            for component in find_documented(database, repository_id)
            if component.component_id not in development
        ]
        for repository_id in DATASET
    }


def choose_development(database: Database) -> dict[str, list[AnyComponent]]:
    """Choose the components to save in DEVELOPMENT_FILE.

    The choice looks random, but it is always the same for the same components.
    This was only used once. Use `get_development` for everything else.
    """
    chosen = {DEVELOPMENT_REPOSITORY: find_documented(database, DEVELOPMENT_REPOSITORY)}
    for repository_id in DATASET:
        by_kind = defaultdict(list)
        for component in find_documented(database, repository_id):
            if is_english(component):
                by_kind[component.kind].append(component)
        chosen[repository_id] = [
            component
            for kind, count in DEVELOPMENT_COUNTS.items()
            for component in sorted(by_kind[kind], key=_random_order)[:count]
        ]
    return chosen


def _load_development_ids() -> dict[str, list[str]]:
    return json.loads(DEVELOPMENT_FILE.read_text(encoding="utf-8"))


def _random_order(component: AnyComponent) -> str:
    return hashlib.sha256(component.component_id.encode()).hexdigest()
