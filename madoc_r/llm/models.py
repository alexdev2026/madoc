"""The local models that MADoc's agents use, and how they must be loaded.

Every role's model is loaded in LM Studio at its full context, and all of them
stay loaded during a run. Check them with `python -m llm.models check`, or load
any that are missing with `python -m llm.models load`.

The memory costs come from the Phase 2 spike (report/phase2_spike.md). Reading
a long prompt needs much more memory than its KV cache, because each chunk of
the prompt is compared with the whole context. So these costs are measured, not
calculated.
"""

import argparse
import json
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

from config.paths import LMSTUDIO_CLI, LMSTUDIO_MODELS_DIR
from llm.client import ModelClient, ModelError, ModelSettings

# Tokens that the chat template adds around each message, and once for the whole
# conversation. The real number depends on the model. A little too many only
# makes a request wait for memory slightly longer.
TOKENS_PER_MESSAGE = 8
TOKENS_PER_CONVERSATION = 16


class Role(StrEnum):
    ORCHESTRATOR = "orchestrator"
    WORKER = "worker"
    REDUCER = "reducer"
    WRITER = "writer"


@dataclass(frozen=True)
class ModelProfile:
    identifier: str  # The name used in requests.
    model_key: str  # The key that LM Studio loads it from.
    folder: Path  # The downloaded files, for the tokenizer.
    context_length: int  # Always the model's full context.
    # How many requests it runs at once. Phi-4-mini must use 1: with more, LM
    # Studio runs it through mlx-vlm, whose RoPE gives wrong results after
    # 4,096 tokens.
    parallel: int
    # Extra wired memory while a prompt is read, per 1,000 input tokens.
    peak_gib_per_1k_tokens: float
    weights_gib: float  # Memory used once loaded, before any request.

    def load_command(self) -> list[str]:
        return [
            str(LMSTUDIO_CLI),
            "load",
            self.model_key,
            "--identifier",
            self.identifier,
            "--context-length",
            str(self.context_length),
            "--parallel",
            str(self.parallel),
            "-y",
        ]


QWEN = ModelProfile(
    identifier="qwen3.5-4b",
    # The hub key, not the Hugging Face one. Only the hub entry lets
    # `reasoning_effort: none` turn thinking off.
    model_key="qwen/qwen3.5-4b",
    folder=LMSTUDIO_MODELS_DIR / "lmstudio-community" / "Qwen3.5-4B-MLX-4bit",
    context_length=262_144,
    parallel=2,
    peak_gib_per_1k_tokens=0.133,  # 31.4 GiB for 237,102 tokens.
    weights_gib=2.85,
)
GEMMA = ModelProfile(
    identifier="gemma-4-e4b",
    model_key="google/gemma-4-e4b",
    folder=LMSTUDIO_MODELS_DIR / "lmstudio-community" / "gemma-4-E4B-it-MLX-4bit",
    context_length=131_072,
    parallel=4,
    peak_gib_per_1k_tokens=0.087,  # 11.0 GiB for 127,216 tokens.
    weights_gib=6.39,
)
PHI = ModelProfile(
    identifier="phi-4-mini",
    model_key="phi-4-mini-instruct",
    folder=LMSTUDIO_MODELS_DIR / "mlx-community" / "Phi-4-mini-instruct-4bit",
    context_length=131_072,
    parallel=1,
    peak_gib_per_1k_tokens=0.269,  # 30.3 GiB for 112,928 tokens.
    weights_gib=2.03,
)

# A candidate writer, tried against Phi-4-mini on 2026-12-02. LM Studio has no
# hub entry for it, so ~/.lmstudio/hub/models/madoc/granite-4.2-3b/ was made to
# let requests turn thinking off.
GRANITE = ModelProfile(
    identifier="granite-4.2-3b",
    model_key="madoc/granite-4.2-3b",
    folder=LMSTUDIO_MODELS_DIR / "lmstudio-community" / "granite-4.2-3b-MLX-4bit",
    context_length=131_072,
    # Plain RoPE, so the batched MLX path is safe (correct at 41K tokens).
    parallel=4,
    peak_gib_per_1k_tokens=0.212,  # 27.1 GiB for 128,044 tokens.
    weights_gib=1.9,
)

# Another candidate writer, tried on 2026-12-02: a hybrid of Mamba-2 and
# attention layers (4 of 40), with no positional encoding, so the batched MLX
# path is safe (correct at 120K tokens with parallel 4). LM Studio's own
# download stalled, so the files (SHA-256 checked) are in a madoc/ folder.
GRANITE_TINY = ModelProfile(
    identifier="granite-4-h-tiny",
    model_key="granite-4.0-h-tiny-mlx",
    folder=LMSTUDIO_MODELS_DIR / "madoc" / "granite-4.0-h-tiny-MLX-4bit",
    context_length=131_072,
    parallel=4,
    peak_gib_per_1k_tokens=0.077,  # 9.2 GiB for 119,772 tokens.
    weights_gib=3.65,
)

# Another candidate writer, tried on 2026-12-02. LM Studio's download stalled,
# so the files (SHA-256 checked) are in a madoc/ folder. It does not think
# unless asked to, and is correct at 124K tokens with parallel 4.
GEMMA_E2B = ModelProfile(
    identifier="gemma-4-e2b",
    model_key="gemma-4-e2b-it-mlx",
    folder=LMSTUDIO_MODELS_DIR / "madoc" / "gemma-4-E2B-it-MLX-4bit",
    context_length=131_072,
    parallel=4,
    peak_gib_per_1k_tokens=0.076,  # 9.5 GiB for 124,418 tokens.
    weights_gib=4.07,
)

PROFILES: dict[Role, ModelProfile] = {
    Role.ORCHESTRATOR: QWEN,
    Role.WORKER: GEMMA,
    Role.REDUCER: QWEN,  # The same loaded model, with another prompt.
    # Chosen by the user on 2026-12-02, with the guided prompt in writer/prompt.py.
    Role.WRITER: GEMMA_E2B,
}

EMBEDDING_MODEL = "text-embedding-nomic-embed-text-v1.5"


def distinct_profiles(profiles: Iterable[ModelProfile]) -> list[ModelProfile]:
    """Each model once, as one loaded model can have several roles."""
    return list({profile.identifier: profile for profile in profiles}.values())


@cache
def _tokenizer(path: Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))


def count_tokens(profile: ModelProfile, text: str) -> int:
    """Count the tokens in some text exactly, with the model's own tokenizer."""
    tokenizer = _tokenizer(profile.folder / "tokenizer.json")
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def count_message_tokens(profile: ModelProfile, messages: list[dict[str, Any]]) -> int:
    """Estimate the input tokens of a request.

    The text is counted exactly, and so are the tool calls that earlier replies
    made. The chat template adds a few more tokens, which are estimated.
    """
    text_tokens = sum(
        count_tokens(profile, message.get("content") or "")
        + (
            count_tokens(profile, json.dumps(message["tool_calls"]))
            if message.get("tool_calls")
            else 0
        )
        for message in messages
    )
    return (
        text_tokens
        + TOKENS_PER_MESSAGE * len(messages)
        + TOKENS_PER_CONVERSATION
    )


def check_models(
    client: ModelClient, profiles: Iterable[ModelProfile], *, probe: bool = False
) -> list[str]:
    """Return a problem for each model that is not loaded as it must be.

    With `probe`, also send each model a tiny request, and check that it does
    not think first. Thinking would use up the output tokens.
    """
    problems = []
    for profile in distinct_profiles(profiles):
        try:
            client.get_model_details(
                profile.identifier, context_length=profile.context_length
            )
            if probe:
                response = client.generate(
                    [{"role": "user", "content": "Reply with the word OK."}],
                    ModelSettings(model=profile.identifier, max_tokens=16),
                )
                if response.reasoning_tokens or not response.text.strip():
                    problems.append(
                        f"{profile.identifier} thinks before replying "
                        f"({response.reasoning_tokens} reasoning tokens)"
                    )
        except ModelError as error:
            problems.append(str(error))
    return problems


def load_models(client: ModelClient, profiles: Iterable[ModelProfile]) -> None:
    """Load each model that is not already loaded as it must be."""
    for profile in distinct_profiles(profiles):
        if not check_models(client, [profile]):
            print(f"{profile.identifier} is already loaded")
            continue
        # A copy loaded with other settings must go first. Otherwise LM Studio
        # would give the new one another identifier.
        subprocess.run(
            [str(LMSTUDIO_CLI), "unload", profile.identifier],
            capture_output=True,
            check=False,
        )
        print(f"Loading {profile.identifier}...")
        subprocess.run(profile.load_command(), check=True, capture_output=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("action", choices=["check", "load"])
    arguments = parser.parse_args()
    client = ModelClient()
    profiles = PROFILES.values()
    if arguments.action == "load":
        load_models(client, profiles)
    problems = check_models(client, profiles, probe=True)
    for problem in problems:
        print(f"Problem: {problem}", file=sys.stderr)
    if not problems:
        print("All models are loaded with their full context.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
