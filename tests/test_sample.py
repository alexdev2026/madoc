import json
import random
from collections import Counter

import pytest

from experiments import sample, targets
from experiments.sample import Features, choose_sample, compare, measure, save_sample
from preprocessing.discovery import discover_repository
from preprocessing.pipeline import process_repository
from storage.database import Database

SOURCE = '''\
import helper


def add(x, y):
    """Add two numbers together and give back the final result."""
    if not x:
        raise ValueError
    return x + y


class Empty:
    """A class."""


def numbers():
    """Yield numbers."""
    yield 1
'''


@pytest.fixture
def database(tmp_path, monkeypatch):
    root = tmp_path / "demo"
    root.mkdir()
    (root / "mod.py").write_text(SOURCE)
    (root / "helper.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(targets, "DATASET", ("demo",))
    path = tmp_path / "development.json"
    path.write_text('{"demo": []}')
    monkeypatch.setattr(targets, "DEVELOPMENT_FILE", path)
    with Database(tmp_path / "madoc.db") as database:
        database.save(process_repository(discover_repository(root)))
        yield database


@pytest.fixture(autouse=True)
def quick_search(monkeypatch):
    monkeypatch.setattr(sample, "STARTS", 50)
    monkeypatch.setattr(sample, "SWAPS", 300)


def make_features(count=400, seed=0):
    generator = random.Random(seed)
    items = []
    for number in range(count):
        repository = ("small", "large")[number % 4 != 0]
        kind = ("class", "method", "function")[number % 3]
        is_function = kind != "class"
        items.append(
            Features(
                component_id=f"{repository}::file{number % 50}.py::item{number}",
                repository_id=repository,
                kind=kind,
                file_characters=generator.randint(100, 50_000),
                dependency_files=generator.choice([0, 0, 1, 5, 40]),
                dependency_characters=generator.randint(0, 900_000),
                component_characters=generator.randint(50, 20_000),
                original_words=generator.randint(1, 80),
                parameters=generator.randint(0, 4) if is_function else -1,
                exceptions=generator.choice([0, 0, 0, 1]) if is_function else -1,
                returns_value=is_function and generator.random() < 0.5,
                yields=is_function and generator.random() < 0.05,
                is_english=generator.random() < 0.98,
            )
        )
    return items


def test_measure_reads_the_code(database):
    components = {item.name: item for item in targets.find_documented(database, "demo")}
    add, empty, numbers = measure(
        database, [components["add"], components["Empty"], components["numbers"]]
    )

    assert (add.kind, add.parameters, add.exceptions, add.returns_value) == (
        "function",
        2,
        1,
        True,
    )
    assert add.dependency_files == 1
    assert add.dependency_characters == len("VALUE = 1\n")
    assert add.file_characters == len(database.get_cleaned_source("demo::mod.py"))
    assert add.original_words == 10
    assert (empty.parameters, empty.exceptions, empty.returns_value) == (-1, -1, False)
    assert numbers.yields


def test_sample_has_each_stratum_in_proportion():
    features = make_features()
    chosen = choose_sample(features, size=40)

    assert len(chosen) == len(set(chosen)) == 40
    strata = Counter(item.stratum for item in features if item.component_id in chosen)
    for stratum, count in Counter(item.stratum for item in features).items():
        assert abs(strata[stratum] - count * 40 / len(features)) < 1


def test_sample_includes_the_largest_inputs():
    features = make_features()
    chosen = set(choose_sample(features, size=40))

    largest_file = max(item.file_characters for item in features)
    most_context = max(item.dependency_characters for item in features)
    assert any(
        item.file_characters == largest_file and item.component_id in chosen
        for item in features
    )
    assert any(
        item.dependency_characters == most_context and item.component_id in chosen
        for item in features
    )
    for name, count in sample.LARGE_COUNTS.items():
        values = sorted(getattr(item, name) for item in features)
        threshold = values[int(sample.LARGE * (len(values) - 1))]
        large = [item for item in features if getattr(item, name) >= threshold]
        assert sum(item.component_id in chosen for item in large) >= count


def test_sample_is_always_the_same():
    features = make_features()

    assert choose_sample(features, size=40) == choose_sample(features, size=40)


def test_sample_keeps_the_evaluation_order():
    features = make_features()
    chosen = choose_sample(features, size=40)
    order = [item.component_id for item in features]

    assert chosen == sorted(chosen, key=order.index)


def test_sample_is_closer_than_a_random_one():
    features = make_features()
    goal = sample._Goal(features, 40)
    chosen = set(choose_sample(features, size=40))
    by_id = [item for item in features if item.component_id in chosen]
    random_sample = random.Random(1).sample(features, 40)

    assert goal.distance(by_id) < goal.distance(random_sample)


def test_comparison_reports_every_feature():
    features = make_features()
    result = compare(features, choose_sample(features, size=40))

    assert set(result) == {*sample.NUMBERS, *sample.FLAGS}
    assert all(0 <= value <= 1 for value, _ in result.values())


def test_saved_sample_can_be_loaded(database, monkeypatch, tmp_path):
    path = tmp_path / "sample.json"
    save_sample(["demo::mod.py::numbers", "demo::mod.py::add"], path)
    monkeypatch.setattr(sample, "SAMPLE_FILE", path)

    loaded = sample.get_sample(database)

    assert [item.name for item in loaded["demo"]] == ["add", "numbers"]


def test_sample_must_be_in_the_evaluation(database, monkeypatch, tmp_path):
    path = tmp_path / "sample.json"
    path.write_text('{"demo": ["demo::mod.py::missing"]}')
    monkeypatch.setattr(sample, "SAMPLE_FILE", path)

    with pytest.raises(LookupError):
        sample.get_sample(database)


def test_saved_sample():
    saved = json.loads(sample.SAMPLE_FILE.read_text())
    ids = [item for items in saved.values() for item in items]
    development = {
        item for items in targets._load_development_ids().values() for item in items
    }

    assert set(saved) <= set(targets.DATASET)
    assert len(ids) == len(set(ids)) == sample.SIZE
    assert not development & set(ids)
    for repository_id, items in saved.items():
        assert all(item.startswith(f"{repository_id}::") for item in items)
