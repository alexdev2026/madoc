import dataclasses

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from llm.models import PROFILES


@pytest.fixture
def profiles(tmp_path):
    """The real profiles, with a tokenizer that counts one token per word.

    Tests then never need the models that LM Studio has downloaded.
    """
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    return {
        role: dataclasses.replace(profile, folder=tmp_path)
        for role, profile in PROFILES.items()
    }
