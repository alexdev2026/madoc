"""The reducer agent: shorten dependency notes that do not fit in the writer.

It only runs when the writer's input would be longer than its context, after
the relevant records have already been chosen without an LLM. It gets the
dependency notes and the target's source, and keeps what matters for the
target. The full cleaned file is never reduced.

The reduced notes are only used for that request. The stored artifacts do not
change. If the notes do not fit in the reducer either, they are reduced in
batches. Models often write more than they are asked to, so a result that is
still too long is summarised again, up to MAX_ROUNDS times. If it is still too
long after that, or a reply is cut off, the task is recorded as a context-limit
failure. Nothing is cut off silently.
"""

from agents.calls import AgentCaller
from llm.client import ContextLimitError
from llm.models import Role, count_message_tokens, count_tokens
from storage.database import AgentCall

SYSTEM_PROMPT = """\
You summarise notes about code that a Python component uses, so that another \
model can write that component's documentation from them.

Keep the facts that could matter for documenting the code in <target>: what \
the code it uses does, what it returns, which exceptions it raises and when, \
and its side effects. Leave out facts that do not matter for <target>, and \
facts that are repeated. Do not add anything that the notes do not say.

Do not copy the notes. Write one short line for each thing that is still \
needed, in the form "path: name: facts". Reply with only those lines."""

# Models write more than they are asked to, so ask for fewer words than the
# tokens that are left. A word is about 1.3 tokens.
_WORDS_PER_TOKEN = 0.5

# Room left in the reducer's context for its own instructions and the target.
_BATCH_MARGIN = 0.9
MAX_ROUNDS = 3
# A reply may be longer than what is asked for, as long as another round can
# shorten it. Cutting it off would lose facts.
_OUTPUT_ALLOWANCE = 2


def create_messages(notes: str, target_source: str, max_tokens: int) -> list[dict[str, str]]:
    words = max(int(max_tokens * _WORDS_PER_TOKEN), 1)
    user = (
        f"<dependencies>\n{notes.strip()}\n</dependencies>\n\n"
        f"<target>\n{target_source.rstrip()}\n</target>\n\n"
        f"Summarise the notes in <dependencies> in at most {words} words."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def reduce_notes(
    caller: AgentCaller,
    log: list[AgentCall],
    task_id: str,
    notes: str,
    target_source: str,
    budget_tokens: int,
) -> str:
    """Return the notes shortened to fit in `budget_tokens` of the writer.

    Raises ContextLimitError if that is not possible.
    """
    writer = caller.profiles[Role.WRITER]
    for _ in range(MAX_ROUNDS):
        notes = _reduce_once(caller, log, task_id, notes, target_source, budget_tokens)
        if count_tokens(writer, notes) <= budget_tokens:
            return notes
    raise ContextLimitError(
        f"the reduced notes are longer than the {budget_tokens} tokens left "
        f"in {writer.identifier}, after {MAX_ROUNDS} rounds"
    )


def _reduce_once(
    caller: AgentCaller,
    log: list[AgentCall],
    task_id: str,
    notes: str,
    target_source: str,
    budget_tokens: int,
) -> str:
    batches = _batches(notes, target_source, budget_tokens, caller)
    share = max(budget_tokens // len(batches), 1)
    reduced = []
    for batch in batches:
        messages = create_messages(batch, target_source, share)
        response = caller.call(
            log, Role.REDUCER, task_id, messages, max_tokens=share * _OUTPUT_ALLOWANCE
        )
        if response.finish_reason != "stop" or not response.text.strip():
            raise ContextLimitError(
                f"the reducer did not finish ({response.finish_reason}) "
                f"within {share * _OUTPUT_ALLOWANCE} tokens"
            )
        reduced.append(_strip_tags(response.text))
    return "\n\n".join(reduced)


def _batches(
    notes: str, target_source: str, budget_tokens: int, caller: AgentCaller
) -> list[str]:
    """Split the notes at dependency boundaries if they do not fit at once."""
    reducer = caller.profiles[Role.REDUCER]
    limit = int(reducer.context_length * _BATCH_MARGIN) - budget_tokens
    if count_message_tokens(reducer, create_messages(notes, target_source, budget_tokens)) <= limit:
        return [notes]
    blocks = [block for block in notes.split("\n\n") if block.strip()]
    batches, current = [], []
    for block in blocks:
        trial = "\n\n".join([*current, block])
        size = count_message_tokens(reducer, create_messages(trial, target_source, budget_tokens))
        if current and size > limit:
            batches.append("\n\n".join(current))
            current = [block]
        else:
            current.append(block)
    if current:
        batches.append("\n\n".join(current))
    for batch in batches:
        size = count_message_tokens(reducer, create_messages(batch, target_source, budget_tokens))
        if size > reducer.context_length:
            raise ContextLimitError(
                "one dependency's notes do not fit in the reducer's context"
            )
    return batches


def _strip_tags(text: str) -> str:
    """Remove <dependencies> tags that the model may copy around its reply."""
    text = text.strip()
    text = text.removeprefix("<dependencies>").removesuffix("</dependencies>")
    return text.strip()
