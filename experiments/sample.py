"""Choose a smaller sample of the evaluation components that looks like all of them.

Scores on the sample should be close to scores on the whole evaluation, so slow
setups can be compared quickly. The sample is chosen only from facts about the
code, never from a model's results, so it does not favour any model.

The chosen IDs are saved in SAMPLE_FILE. Choose them once with:
uv run python -m experiments.sample
"""

import argparse
import bisect
import hashlib
import json
import random
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from config.paths import DATABASE_PATH
from experiments.targets import AnyComponent, get_evaluation, is_english
from preprocessing.metadata import FunctionComponent
from storage.database import Database

SAMPLE_FILE = Path(__file__).with_name("sample_components.json")
SIZE = 300
# Random samples to start from, and changes to try on the best one. Both are
# fixed, so the same components always give the same sample.
STARTS = 2000
SWAPS = 6000
# Components above this fraction of all components count as very large.
LARGE = 0.98
# How many very large ones the sample must have. This is a little more than
# their share, so that the sample also tests the hardest inputs.
LARGE_COUNTS = {"file_characters": 3, "dependency_characters": 3, "component_characters": 3}


@dataclass(frozen=True)
class Features:
    """Facts about a component that can affect how well it is documented."""

    component_id: str
    repository_id: str
    kind: str
    file_characters: int  # Its whole cleaned file, as in Baseline 1.
    dependency_files: int  # Direct and indirect.
    dependency_characters: int  # All of them together, as in Baseline 2.
    component_characters: int
    original_words: int
    parameters: int  # Not counting `self` or `cls`. -1 for a class.
    exceptions: int  # That the code raises directly. -1 for a class.
    returns_value: bool
    yields: bool
    is_english: bool

    @property
    def stratum(self) -> tuple[str, str]:
        return self.repository_id, self.kind


# Compared by their whole distribution.
NUMBERS = (
    "file_characters",
    "dependency_characters",
    "dependency_files",
    "component_characters",
    "original_words",
    "parameters",
    "exceptions",
)
# Compared by how often they are true.
FLAGS: dict[str, Callable[[Features], bool]] = {
    "no_dependencies": lambda item: item.dependency_files == 0,
    "original_has_10_words": lambda item: item.original_words >= 10,
    "is_english": lambda item: item.is_english,
    "returns_value": lambda item: item.returns_value,
    "yields": lambda item: item.yields,
    "has_parameters": lambda item: item.parameters > 0,
    "raises": lambda item: item.exceptions > 0,
}


def measure(database: Database, components: Sequence[AnyComponent]) -> list[Features]:
    """Return the features of each component, in the same order."""
    files: dict[str, tuple[int, int, int]] = {}
    features = []
    for component in components:
        file_id = component.component_id.rpartition("::")[0]
        if file_id not in files:
            dependencies = database.get_all_dependencies(file_id)
            files[file_id] = (
                len(database.get_cleaned_source(file_id)),
                len(dependencies),
                sum(len(database.get_cleaned_source(item)) for item in dependencies),
            )
        file_characters, dependency_files, dependency_characters = files[file_id]
        is_function = isinstance(component, FunctionComponent)
        features.append(
            Features(
                component_id=component.component_id,
                repository_id=component.component_id.partition("::")[0],
                kind=str(component.kind),
                file_characters=file_characters,
                dependency_files=dependency_files,
                dependency_characters=dependency_characters,
                component_characters=len(
                    database.get_component_source(component.component_id)
                ),
                original_words=len((component.docstring or "").split()),
                parameters=(
                    sum(not item.is_receiver for item in component.parameters)
                    if is_function
                    else -1
                ),
                exceptions=_count_exceptions(component) if is_function else -1,
                returns_value=is_function and component.returns_value,
                yields=is_function and component.yields,
                is_english=is_english(component),
            )
        )
    return features


def choose_sample(features: Sequence[Features], size: int = SIZE) -> list[str]:
    """Return the IDs of a sample that has the same mix as all the components.

    Each repository and kind of component gets its share of the sample. The
    component in the largest file and the one with the most dependency source
    are always included, and there must be a few other very large ones. Within
    those rules, the sample whose features are closest to all the components
    is kept. Only code facts are used, never results.
    """
    population = list(features)
    goal = _Goal(population, size)
    quotas = _quotas(population, size)
    by_stratum = defaultdict(list)
    for item in population:
        by_stratum[item.stratum].append(item)
    required = _required(population)
    for item in required:
        if quotas[item.stratum] == 0:
            raise ValueError(f"{item.component_id} is too rare to include")
        quotas[item.stratum] -= 1

    best: tuple[float, int, list[Features]] | None = None
    for seed in range(STARTS):
        generator = random.Random(seed)
        sample = list(required)
        for stratum in sorted(by_stratum):
            choices = [item for item in by_stratum[stratum] if item not in required]
            sample += generator.sample(choices, quotas[stratum])
        if goal.has_large(sample):
            distance = goal.distance(sample)
            if best is None or distance < best[0]:
                best = (distance, seed, sample)
    if best is None:
        raise ValueError("no sample has enough very large components")

    # Swap one component at a time for another of the same kind and repository,
    # and keep the change if the sample gets closer.
    distance, seed, sample = best
    generator = random.Random(1_000_000 + seed)
    for _ in range(SWAPS):
        position = generator.randrange(len(sample))
        if sample[position] in required:
            continue
        replacement = generator.choice(by_stratum[sample[position].stratum])
        if replacement in sample:
            continue
        changed = [*sample[:position], replacement, *sample[position + 1 :]]
        if goal.has_large(changed) and (new := goal.distance(changed)) < distance:
            sample, distance = changed, new
    chosen = {item.component_id for item in sample}
    return [item.component_id for item in population if item.component_id in chosen]


def compare(
    features: Sequence[Features], sample_ids: Sequence[str]
) -> dict[str, tuple[float, float]]:
    """Return how far the sample is from all components, for each feature.

    Numbers give the largest gap between their cumulative distributions, and
    flags give how often they are true in the sample and in all components.
    """
    population = list(features)
    chosen = set(sample_ids)
    sample = [item for item in population if item.component_id in chosen]
    goal = _Goal(population, len(sample))
    result = {name: (goal.gap(sample, name), 0.0) for name in NUMBERS}
    for name, flag in FLAGS.items():
        result[name] = (
            sum(map(flag, sample)) / len(sample),
            sum(map(flag, population)) / len(population),
        )
    return result


SAMPLE_SUFFIX = "_sample"


def get_components(
    database: Database, *, sample: bool
) -> tuple[dict[str, list[AnyComponent]], str]:
    """The components to run on, and the suffix for the names of their runs.

    Runs on the sample get their own names, so they never mix with runs on the
    whole evaluation.
    """
    if sample:
        return get_sample(database), SAMPLE_SUFFIX
    return get_evaluation(database), ""


def get_sample(database: Database) -> dict[str, list[AnyComponent]]:
    """Return the saved sample, by repository, in the evaluation's order."""
    chosen = {
        component_id
        for component_ids in _load_sample_ids().values()
        for component_id in component_ids
    }
    sample = {
        repository_id: [item for item in items if item.component_id in chosen]
        for repository_id, items in get_evaluation(database).items()
    }
    found = sum(len(items) for items in sample.values())
    if found != len(chosen):
        raise LookupError(f"{len(chosen) - found} sample components are not evaluated")
    return sample


class _Goal:
    """Measure how far a sample is from all the components."""

    def __init__(self, population: Sequence[Features], size: int) -> None:
        self.size = size
        self.thresholds = {
            name: sorted(getattr(item, name) for item in population)[
                int(LARGE * (len(population) - 1))
            ]
            for name in LARGE_COUNTS
        }
        # Each number's cumulative distribution, at up to 401 points.
        self.points = {}
        for name in NUMBERS:
            values = sorted(getattr(item, name) for item in population)
            distinct = sorted(set(values))
            if len(distinct) > 401:
                last = len(values) - 1
                distinct = sorted({values[step * last // 400] for step in range(401)})
            self.points[name] = [
                (value, bisect.bisect_right(values, value) / len(values))
                for value in distinct
            ]
        self.shares = {
            name: sum(map(flag, population)) / len(population)
            for name, flag in FLAGS.items()
        }

    def has_large(self, sample: Sequence[Features]) -> bool:
        return all(
            sum(getattr(item, name) >= self.thresholds[name] for item in sample) >= count
            for name, count in LARGE_COUNTS.items()
        )

    def gap(self, sample: Sequence[Features], name: str) -> float:
        values = sorted(getattr(item, name) for item in sample)
        return max(
            abs(bisect.bisect_right(values, value) / len(values) - share)
            for value, share in self.points[name]
        )

    def distance(self, sample: Sequence[Features]) -> float:
        numbers = sum(self.gap(sample, name) for name in NUMBERS)
        flags = sum(
            abs(sum(map(flag, sample)) / len(sample) - self.shares[name])
            for name, flag in FLAGS.items()
        )
        return numbers + flags


def _quotas(population: Sequence[Features], size: int) -> dict[tuple[str, str], int]:
    """Share the sample between strata by their size, rounding fairly."""
    counts = defaultdict(int)
    for item in population:
        counts[item.stratum] += 1
    exact = {stratum: count * size / len(population) for stratum, count in counts.items()}
    quotas = {stratum: int(value) for stratum, value in exact.items()}
    by_remainder = sorted(exact, key=lambda stratum: (quotas[stratum] - exact[stratum], stratum))
    for stratum in by_remainder[: size - sum(quotas.values())]:
        quotas[stratum] += 1
    return quotas


def _required(population: Sequence[Features]) -> list[Features]:
    """Return one component from the largest file, and one from the file with
    the most dependency source. Ties are broken by a hash of the ID."""
    required = []
    for name in ("file_characters", "dependency_characters"):
        largest = max(getattr(item, name) for item in population)
        candidates = [item for item in population if getattr(item, name) == largest]
        choice = min(candidates, key=lambda item: _hash(item.component_id))
        if choice not in required:
            required.append(choice)
    return required


def _count_exceptions(component: FunctionComponent) -> int:
    # The same rule as the static checks: only names that look like classes.
    names = {
        item.exception.rpartition(".")[2]
        for item in component.raises
        if item.exception is not None
    }
    return sum(name.lstrip("_")[:1].isupper() for name in names)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _load_sample_ids() -> dict[str, list[str]]:
    return json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))


def save_sample(sample_ids: Sequence[str], path: Path = SAMPLE_FILE) -> None:
    by_repository: Mapping[str, list[str]] = defaultdict(list)
    for component_id in sample_ids:
        by_repository[component_id.partition("::")[0]].append(component_id)
    path.write_text(json.dumps(by_repository, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replace", action="store_true", help="choose it again")
    args = parser.parse_args()
    if SAMPLE_FILE.exists() and not args.replace:
        print(f"{SAMPLE_FILE.name} already exists. Use --replace to choose again.")
        return 1
    with Database(DATABASE_PATH) as database:
        components = [item for items in get_evaluation(database).values() for item in items]
        features = measure(database, components)
    sample_ids = choose_sample(features)
    save_sample(sample_ids)
    for name, (value, other) in compare(features, sample_ids).items():
        detail = f"{value:.3f}" if name in NUMBERS else f"{value:.3f} against {other:.3f}"
        print(f"{name}: {detail}")
    print(f"Saved {len(sample_ids)} components in {SAMPLE_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
