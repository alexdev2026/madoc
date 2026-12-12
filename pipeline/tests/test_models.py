import dataclasses

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from llm.client import ModelResponse
from llm.models import (
    PHI,
    PROFILES,
    QWEN,
    TOKENS_PER_CONVERSATION,
    TOKENS_PER_MESSAGE,
    Role,
    check_models,
    count_message_tokens,
    count_tokens,
    distinct_profiles,
)


@pytest.fixture
def profile(tmp_path):
    """A profile whose tokenizer splits on spaces, so counts are easy to check."""
    vocabulary = {"[UNK]": 0, "hello": 1, "world": 2}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return dataclasses.replace(PHI, folder=tmp_path)


def test_every_role_has_a_model_at_full_context():
    assert set(PROFILES) == set(Role)
    assert PROFILES[Role.REDUCER] is PROFILES[Role.ORCHESTRATOR] is QWEN
    assert [p.identifier for p in distinct_profiles(PROFILES.values())] == [
        "qwen3.5-4b",
        "gemma-4-e4b",
        "gemma-4-e2b",
    ]
    # The reducer only runs when the writer's context is too small, so it must
    # have more.
    assert QWEN.context_length > PROFILES[Role.WRITER].context_length


def test_phi_runs_one_request_at_a_time():
    # With more, LM Studio's batched MLX path gives wrong results after 4,096
    # tokens (report/phase2_spike.md).
    assert PHI.parallel == 1
    assert "--parallel" in PHI.load_command()
    assert PHI.load_command()[PHI.load_command().index("--parallel") + 1] == "1"


def test_qwen_is_loaded_from_its_hub_entry():
    # Only the hub entry lets requests turn thinking off.
    assert QWEN.model_key == "qwen/qwen3.5-4b"


def test_count_tokens(profile):
    assert count_tokens(profile, "hello world hello") == 3
    messages = [
        {"role": "system", "content": "hello"},
        {"role": "user", "content": "world world"},
    ]
    assert count_message_tokens(profile, messages) == (
        3 + 2 * TOKENS_PER_MESSAGE + TOKENS_PER_CONVERSATION
    )


class FakeClient:
    def __init__(self, loaded, reasoning_tokens=0):
        self.loaded = loaded
        self.reasoning_tokens = reasoning_tokens

    def get_model_details(self, model, *, context_length=None):
        from llm.client import ModelUnavailableError

        if self.loaded.get(model) != context_length:
            raise ModelUnavailableError(f"{model} is not loaded right")
        return {}

    def generate(self, messages, settings):
        return ModelResponse("OK", "stop", 5, 1, self.reasoning_tokens, 0.1)


def test_check_models():
    loaded = {p.identifier: p.context_length for p in distinct_profiles(PROFILES.values())}

    assert check_models(FakeClient(loaded), PROFILES.values(), probe=True) == []

    problems = check_models(FakeClient({**loaded, "gemma-4-e2b": 8192}), PROFILES.values())
    assert problems == ["gemma-4-e2b is not loaded right"]

    thinking = check_models(FakeClient(loaded, 30), [QWEN], probe=True)
    assert thinking == ["qwen3.5-4b thinks before replying (30 reasoning tokens)"]
