"""Tune the writer prompt so that MADoc's context helps instead of hurting.

Phase 2 (2026-12-02). The user allowed changing the whole writer prompt, and the
baselines will be rerun with the chosen one. Each candidate is scored on the 98
development components twice: with the target alone (Baseline 1's input) and
with MADoc's context (the full cleaned file plus the worker records of the code
the target uses). Nothing is saved in the database.

Run: uv run python -m experiments.writer_context_prompts --writer GEMMA_E2B
"""

import argparse
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import llm.models as model_profiles
from agents.calls import AgentCaller
from agents.context import file_path
from agents.schemas import StoredFileArtifact
from agents.writer import OUTPUT_TOKENS, create_context, select_dependencies
from config.paths import DATA_DIR, DATABASE_PATH
from evaluation.report import score_docstring, summarize
from experiments.targets import AnyComponent, get_development
from llm.client import ModelClient, ModelError
from llm.models import PROFILES, Role, check_models
from orchestrator.budget import MemoryBudget
from storage.database import Database
from experiments.prompt_candidates import PROMPTS as PHASE_1_PROMPTS
from writer.response import read_response

# The writer prompt used until 2026-12-02 (the Phase 1 baselines used it).
FIXED_SYSTEM = PHASE_1_PROMPTS["minimal"]

# Worker records (Gemma 4 E4B, guided prompt) for every dependency file that the
# development targets use.
RECORD_RUNS = ("worker_prompt_guided_gemma-4-e4b_2", "writer_dev_records_gemma-4-e4b")

GUIDED_SYSTEM = """\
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

# "guided" with its layout spelled out: its docstrings were right in content but
# often had no blank lines around sections.
GUIDED_LAYOUT_SYSTEM = """\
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

The docstring has this layout. Leave out the sections that do not apply:

One-line summary ending with a period.

Optional longer description.

Args:
    name: What it is.

Returns:
    What is returned.

Raises:
    ErrorType: When it is raised.

- Keep the blank lines shown, and indent each item under a section by 4 spaces.
- In Args:, list every parameter of <target> except self and cls.
- For a class, describe what the class is for. If it has an __init__ method, \
list the parameters of __init__ under Args:.

Reply with only the text of the docstring. Do not include quotes around it, any \
code, a code block or comments about your answer. Never repeat or rewrite the code."""

# "guided" with one sentence about blank lines. The layout skeleton above fixed
# the layout but made the model return code more often.
GUIDED_BLANK_SYSTEM = GUIDED_SYSTEM.replace(
    "- Add Args:, Returns: (or Yields:) and Raises: sections when they apply.",
    "- Add Args:, Returns: (or Yields:) and Raises: sections when they apply. Put \
a blank line after the summary and before each section, and indent the items \
in a section by 4 spaces.",
)

STEPS_SYSTEM = """\
You write Google-style docstrings for Python code.

The user gives you the code to document in <target>, and sometimes <context> \
with related code and notes.

Work like this:
1. Read <target> and note the names it uses.
2. Look up only those names in <context>. Ignore everything else in <context>.
3. Write a docstring for <target> alone: a one-line summary, then Args:, \
Returns: and Raises: sections where they apply.

Reply with only the docstring text. No quotes, no code, no code block and no \
comments."""

OLD_NOTE = (
    "<context> shows the file that contains <target> and notes about the code it "
    "uses. Use it only to understand <target>."
)
SELECT_NOTE = (
    "<context> is background. It contains much more than <target> needs. Use only "
    "the parts that <target> uses, and ignore the rest."
)
REMINDER = "Reply with only the docstring text, not code."


@dataclass(frozen=True)
class Candidate:
    system: str
    context_note: str | None = None  # Only added when there is context.
    reminder: str | None = None  # Always added after the request.

    def messages(
        self, component: AnyComponent, source: str, context: str | None
    ) -> list[dict[str, str]]:
        parts = []
        if context:
            parts.append(f"<context>\n{context.strip()}\n</context>")
        parts.append(f"<target>\n{source.rstrip()}\n</target>")
        if context and self.context_note:
            parts.append(self.context_note)
        request = f"Write the docstring for the {component.kind} `{component.name}` in <target>."
        if self.reminder:
            request += " " + self.reminder
        parts.append(request)
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": "\n\n".join(parts)},
        ]


CANDIDATES = {
    "fixed": Candidate(FIXED_SYSTEM),
    "fixed_note": Candidate(FIXED_SYSTEM, OLD_NOTE),
    "fixed_select": Candidate(FIXED_SYSTEM, SELECT_NOTE, REMINDER),
    "guided": Candidate(GUIDED_SYSTEM, None, REMINDER),
    "steps": Candidate(STEPS_SYSTEM, None, REMINDER),
    "guided_layout": Candidate(GUIDED_LAYOUT_SYSTEM, None, REMINDER),
    "guided_blank": Candidate(GUIDED_BLANK_SYSTEM, None, REMINDER),
}
assert GUIDED_BLANK_SYSTEM != GUIDED_SYSTEM


@dataclass(frozen=True)
class Item:
    component: AnyComponent
    source: str
    file_source: str
    context: str
    has_records: bool


def load_items(database: Database) -> list[Item]:
    artifacts: dict[str, StoredFileArtifact] = {}
    for run_id in RECORD_RUNS:
        for file_id, saved in database.get_artifacts(run_id).items():
            if saved.artifact:
                artifacts[file_id] = StoredFileArtifact.model_validate(saved.artifact)
    items = []
    for components in get_development(database).values():
        for component in components:
            file_id = component.component_id.rsplit("::", 1)[0]
            metadata = database.get_metadata(file_id)
            file_source = database.get_cleaned_source(file_id)
            records, files = select_dependencies(metadata, component.component_id, artifacts)
            items.append(
                Item(
                    component,
                    database.get_component_source(component.component_id),
                    file_source,
                    create_context(file_path(file_id), file_source, records),
                    files > 0,
                )
            )
    return items


def generate(
    caller: AgentCaller, items: list[Item], build: Callable[[Item], list[dict[str, str]]]
) -> list[tuple[str | None, str | None]]:
    def one(item: Item) -> tuple[str | None, str | None]:
        try:
            response = caller.call(
                [], Role.WRITER, "tune", build(item), max_tokens=OUTPUT_TOKENS
            )
        except ModelError as error:
            return None, str(error)
        return read_response(response.text, response.finish_reason)

    with ThreadPoolExecutor(caller.profiles[Role.WRITER].parallel) as pool:
        return list(pool.map(one, items))


def has_code(docstring: str | None) -> bool:
    """A rough check for code that the reply parser let through."""
    return bool(docstring) and (
        "```" in docstring or docstring.lstrip().startswith(("def ", "class ", "@"))
    )


def score(items: list[Item], results: list[tuple[str | None, str | None]]) -> dict:
    def part(selected: list[int]) -> dict:
        scored = [
            score_docstring(
                items[i].component, results[i][0], items[i].file_source, compare=True
            )
            for i in selected
        ]
        summary = summarize(scored)
        static, reference = summary["static"], summary["reference"]
        errors = [results[i][1] or "" for i in selected]
        return {
            "count": len(selected),
            "usable": sum(1 for i in selected if results[i][0]),
            "returned_code": sum("code" in e for e in errors),
            "cut_off": sum("finish" in e for e in errors),
            "accepted_with_code": sum(has_code(results[i][0]) for i in selected),
            "google_style": static["google_style"],
            "parameter_f1": static["parameter_f1"],
            "exception_coverage": static["exception_coverage"],
            "returns_correct": static["returns_correct"],
            "rouge_l": reference["rouge_l"],
            "meteor": reference["meteor"],
        }

    every = list(range(len(items)))
    return {
        "all": part(every),
        "with_records": part([i for i in every if items[i].has_records]),
        "no_records": part([i for i in every if not items[i].has_records]),
    }


def line(name: str, result: dict) -> str:
    def f(value):
        return "  -  " if value is None else f"{value:.3f}"

    return (
        f"{name:28s} usable {result['usable']:3d}/{result['count']:<3d} "
        f"code {result['returned_code']:2d} (+{result['accepted_with_code']} let through) "
        f"cut {result['cut_off']:2d}  google {f(result['google_style'])}  "
        f"F1 {f(result['parameter_f1'])}  exc {f(result['exception_coverage'])}  "
        f"ret {f(result['returns_correct'])}  rougeL {f(result['rouge_l'])}  "
        f"meteor {f(result['meteor'])}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--writer", default="GEMMA_E2B")
    parser.add_argument("--candidates", default=",".join(CANDIDATES))
    # Results files are kept, so a run with other candidates needs its own name.
    parser.add_argument("--suffix", default="")
    arguments = parser.parse_args()

    writer = getattr(model_profiles, arguments.writer)
    client = ModelClient(timeout=3600)
    problems = check_models(client, [writer], probe=True)
    if problems:
        raise SystemExit("\n".join(problems))
    caller = AgentCaller(client, MemoryBudget(), {**PROFILES, Role.WRITER: writer})
    with Database(DATABASE_PATH) as database:
        items = load_items(database)
    print(
        f"writer {writer.identifier}: {len(items)} components, "
        f"{sum(i.has_records for i in items)} with records",
        flush=True,
    )

    results: dict[str, dict] = {}
    replies: dict[str, dict] = {}
    done_plain: dict[tuple, list] = {}
    for name in arguments.candidates.split(","):
        candidate = CANDIDATES[name]
        # Without context, the context note is never used.
        plain_key = (candidate.system, candidate.reminder)
        if plain_key not in done_plain:
            done_plain[plain_key] = generate(
                caller, items, lambda i, c=candidate: c.messages(i.component, i.source, None)
            )
        plain = done_plain[plain_key]
        madoc = generate(
            caller, items, lambda i, c=candidate: c.messages(i.component, i.source, i.context)
        )
        results[name] = {"target_only": score(items, plain), "madoc": score(items, madoc)}
        replies[name] = {
            item.component.component_id: {"target_only": p, "madoc": m}
            for item, p, m in zip(items, plain, madoc)
        }
        for variant in ("target_only", "madoc"):
            for group in ("all", "with_records", "no_records"):
                print(line(f"{name}/{variant}/{group}", results[name][variant][group]), flush=True)

    folder = DATA_DIR / "results"
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"writer_context_prompts_{writer.identifier}{arguments.suffix}"
    (folder / f"{stem}.json").write_text(json.dumps(results, indent=2) + "\n")
    (folder / f"{stem}_replies.json").write_text(json.dumps(replies, indent=1) + "\n")
    print(f"Wrote {folder / stem}.json")


if __name__ == "__main__":
    main()
