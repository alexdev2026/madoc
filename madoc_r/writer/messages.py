"""Create the messages for the writer agent.

Only the writer uses these, both in the baselines and in MADoc. MADoc adds
context to them, such as the rest of the file and its dependencies. Otherwise,
the messages are the same.
"""

from preprocessing.metadata import ClassComponent, FunctionComponent
from writer.prompt import REMINDER


def create_messages(
    system_prompt: str,
    component: ClassComponent | FunctionComponent,
    source: str,
    context: str | None = None,
) -> list[dict[str, str]]:
    """Create the messages that ask for one component's docstring.

    `source` is the component's cleaned source. `context` can be anything else
    that helps to explain it. Neither should have the original docstring.
    """
    parts = []
    if context:
        parts.append(f"<context>\n{context.strip()}\n</context>")
    parts.append(f"<target>\n{source.rstrip()}\n</target>")
    parts.append(
        f"Write the docstring for the {component.kind} `{component.name}` in "
        f"<target>. {REMINDER}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": "\n\n".join(parts)},
    ]
