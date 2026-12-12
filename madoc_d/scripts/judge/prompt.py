"""The judge's rubric, request text and reply schema. The rubric is identical for every request
(it is the system prompt, so it can be cached); nothing names a system, MADoc or a baseline."""

CRITERIA = [
    "functional_correctness",
    "completeness",
    "repository_awareness",
    "faithfulness",
    "clarity",
    "practical_usefulness",
]

RUBRIC = """\
You grade one Python docstring against the code it documents. You are given the target
component's code (its own docstrings removed), the code of other components it uses, and the
docstring to grade. Judge the docstring only against that code. You do not know who or what
wrote it.

Score six criteria, each a whole number from 1 (poor) to 5 (excellent), using these anchors:

1. functional_correctness: Are the docstring's statements about what the component does, its
   parameters, return value, exceptions and side effects true for the code?
   5 = everything stated is correct.
   4 = correct, apart from an imprecise wording that would not mislead a caller.
   3 = one inaccurate or misleading statement about a detail (a parameter, return, exception).
   2 = several inaccurate statements, or one about an important behaviour.
   1 = the main description of what the component does is wrong.
2. completeness: Does it cover what a caller needs: purpose, parameters, return value, raised
   exceptions and important side effects, as they apply to this component?
   5 = nothing a caller needs is missing.
   4 = one minor item missing (e.g. an obvious parameter or a rarely raised exception).
   3 = the purpose is there, but an important item is missing (e.g. what it returns, an
       exception callers must handle, a side effect).
   2 = the purpose is only partly given and several important items are missing.
   1 = little more than a restatement of the name.
   Items that do not apply (no parameters, returns None, raises nothing) are not missing.
3. repository_awareness (only when code from other files is given): Does it correctly explain
   what the component does with the code it uses from other files, where that matters to a
   caller (for example, what a called helper returns, raises or changes)?
   5 = the interactions that matter are explained correctly, or the use of other files is
       incidental and the docstring rightly does not dwell on it.
   4 = explained correctly but incompletely.
   3 = mentioned only vaguely (e.g. by name, without what it does), or partly wrong.
   2 = an interaction that matters is ignored, or mostly described wrongly.
   1 = several interactions that matter are ignored or described wrongly.
4. faithfulness: Does it avoid inventing behaviour, parameters, exceptions or guarantees?
   5 = nothing invented.
   4 = a vague or slightly overstated claim, but nothing a caller would rely on wrongly.
   3 = one invented or unsupported detail.
   2 = several invented details.
   1 = largely invented.
5. clarity: Is it clear and concise, and does every sentence tell the reader something the
   code's names and signature do not already make obvious?
   5 = clear and concise; no padding.
   4 = clear, with a little redundancy or awkward wording.
   3 = understandable but padded, vague, or badly organized; or it partly restates the code
       line by line.
   2 = hard to follow, or mostly a line-by-line restatement or filler.
   1 = confusing or misleading to read.
6. practical_usefulness: Would a developer calling or maintaining this code find it useful?
   5 = very useful: says what the component is for, how to use it and what to watch out for.
   4 = useful, with small gaps.
   3 = somewhat useful: a reader still has to read the code for something important.
   2 = little use beyond the signature.
   1 = useless or harmful (it would mislead a reader).

Rules:
- A statement is a factual error only if the code shown contradicts it, or if it describes
  behaviour the code shown clearly does not have. Code that is not shown (the rest of the
  file, the standard library, third-party packages) may be described without being an error,
  unless the description is implausible.
- Docstring style (Google, reStructuredText, plain prose) does not matter, except as it affects
  clarity.
- Longer is not better. A short docstring that says what a caller needs scores as high as a
  long one that says the same. Mark down padding, repetition, restating the code line by line
  and spelling out what the names already say (clarity, and usefulness if it hides the point).
  Do not mark down a docstring for being short if nothing a caller needs is missing.
- Judge a class docstring as documentation of the class as a whole.
- List every factual error you find. For each, quote the docstring's claim and give the code
  line or statement that contradicts it. An empty list means no errors.
- Write factual_errors and the justification first, then give the scores consistently with them.
"""


def render_request(item: dict, docstring: str) -> tuple[str, str]:
    """The user message in two parts: the code (shared by every candidate of a component, so it
    can be cached) and the docstring to grade."""
    header = f"Repository file: {item['path']}\nComponent: {item['qualified_name']} ({item['kind']})\n"
    if item.get("parent_signature"):
        header += f"Defined inside: {item['parent_signature']}\n"
    parts = [f"<target>\n{header}\n```python\n{item['code']}\n```\n</target>"]

    other = [d for d in item["dependencies"] if d["where"] == "other_file"]
    same = [d for d in item["dependencies"] if d["where"] == "same_file"]
    if other:
        parts.append("<code_from_other_files>\n" + "\n".join(_dep(d) for d in other) + "\n</code_from_other_files>")
    else:
        parts.append("<code_from_other_files>\nNone: this component uses no code from other files of the "
                     "repository (it may use the standard library or third-party packages).\n</code_from_other_files>")
    if same:
        parts.append("<code_from_the_same_file>\n" + "\n".join(_dep(d) for d in same) + "\n</code_from_the_same_file>")
    if item["deps_omitted"] or item["deps_truncated"]:
        parts.append("Note: some of the code this component uses was shortened or left out for length.")
    code = "\n\n".join(parts)

    criteria = "all six criteria" if item["uses_other_files"] else \
        "five criteria (repository_awareness does not apply: no code from other files is used)"
    grade = f"<docstring>\n{docstring}\n</docstring>\n\nGrade this docstring for the component above on {criteria}."
    return code, grade


def _dep(d: dict) -> str:
    return (f"<component file=\"{d['path']}\" name=\"{d['qualified_name']}\" kind=\"{d['kind']}\">\n"
            f"```python\n{d['source']}\n```\n</component>")


def reply_schema(with_repository: bool) -> dict:
    score = {"type": "integer", "enum": [1, 2, 3, 4, 5]}
    criteria = [c for c in CRITERIA if with_repository or c != "repository_awareness"]
    return {
        "type": "object",
        "properties": {
            "factual_errors": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"claim": {"type": "string"}, "evidence": {"type": "string"}},
                    "required": ["claim", "evidence"],
                    "additionalProperties": False,
                },
            },
            "justification": {"type": "string"},
            "scores": {
                "type": "object",
                "properties": {c: score for c in criteria},
                "required": criteria,
                "additionalProperties": False,
            },
        },
        "required": ["factual_errors", "justification", "scores"],
        "additionalProperties": False,
    }
