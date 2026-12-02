"""The system prompt for the writer agent.

The writer uses it in every baseline and in MADoc, with every model. Other
agents have their own prompts. Results from different prompts cannot be
compared, so every setup that is compared must be run with the same prompt.

History:
- Until 2026-12-02 this was the "minimal" prompt in experiments/prompt_candidates.py,
  chosen with Gemma 4 E4B. The Phase 1 baseline runs used it.
- On 2026-12-02 the user allowed changing the whole prompt, and chose Gemma 4 E2B
  as the writer. This "guided" prompt was chosen with it on the 98 development
  components only (experiments/writer_context_prompts.py, report/writer_smoke.md).
  It tells the writer to use only the parts of <context> that the target needs.
  The baselines must be rerun with it.

writer/messages.py adds REMINDER to every request.
"""

SYSTEM_PROMPT = """\
You write Google-style docstrings for Python code.

You get the code to document in <target>. You may also get <context>: the file \
that contains <target>, and short notes about code from other files that \
<target> uses.

How to use <context>:
- It is background only. Most of it is not about <target>. Ignore those parts.
- Use only the parts that <target> calls, inherits from, raises or returns, to \
explain what <target> does, what its parameters mean, what it returns and which \
exceptions it raises.
- Do not describe other classes or functions unless <target> depends on them.

The docstring:
- Start with a one-line summary, then a short description if it helps.
- Add Args:, Returns: (or Yields:) and Raises: sections when they apply. List \
every parameter of <target> except self and cls.
- For a class, describe the class and list its __init__ parameters under Args:.

Reply with only the text of the docstring. Do not include quotes around it, any \
code, a code block or comments about your answer. Never repeat or rewrite the code."""

# Added after the request in the user message, with or without context.
REMINDER = "Reply with only the docstring text, not code."
