"""Writer prompt variants: experiments on top of the teammates' writer prompt, never a change
to their files.

``contract`` (5 Dec 2026, written once and committed before it was run, not tuned): the
teammates' "guided" prompt with only its "How to use <context>:" block replaced. Their prompt
tells the writer to treat <context> as background; this one also asks it to state where what
the target returns, raises or changes depends on code it calls, and to list only exceptions
that the target lets propagate. Everything else in the prompt is theirs, byte for byte.

Why: on the 300-component sample, MADoc-D's docstrings almost never used the dependency
records (5 of 45 that call a function in another file even name it). This tests whether the
prompt was the reason. Results from different prompts are not compared with each other directly (their rule).

Standard library only.
"""

THEIR_BLOCK = (
    "How to use <context>:\n"
    "- It is background only. Most of it is not about <target>. Ignore those parts.\n"
    "- Use only the parts that <target> calls, inherits from, raises or returns, to "
    "explain what <target> does, what its parameters mean, what it returns and which "
    "exceptions it raises.\n"
    "- Do not describe other classes or functions unless <target> depends on them."
)

CONTRACT_BLOCK = (
    "How to use <context>:\n"
    "- It is background only. Most of it is not about <target>. Ignore those parts.\n"
    "- Use only the parts that <target> calls, inherits from, raises or returns, to "
    "explain what <target> does, what its parameters mean, what it returns and which "
    "exceptions it raises.\n"
    "- <dependencies>, if given, describes code from other files that <target> uses. Use it "
    "to get the contract right: if what <target> returns, raises or changes depends on code "
    "it calls, say so in the summary, Returns: or Raises:. For example, a called function "
    "that returns an empty value for a missing file, or raises an exception that <target> "
    "does not catch.\n"
    "- List an exception under Raises: only if <target> lets it reach the caller. Do not "
    "list exceptions that <target> catches.\n"
    "- Do not describe how the called code works inside, and do not describe other classes "
    "or functions unless <target> depends on them."
)

VARIANTS = ("team", "contract")


def writer_prompt(variant: str, team_prompt: str) -> str:
    """The writer's system prompt for a variant, built from their prompt."""
    if variant == "team":
        return team_prompt
    if variant == "contract":
        if team_prompt.count(THEIR_BLOCK) != 1:
            raise ValueError("the teammates' writer prompt changed: update writer_prompts.THEIR_BLOCK first")
        return team_prompt.replace(THEIR_BLOCK, CONTRACT_BLOCK)
    raise ValueError(f"writer_prompt must be one of {VARIANTS}, not {variant!r}")
