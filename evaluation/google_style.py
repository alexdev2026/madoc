"""Read Google-style docstrings and find mistakes in their format.

Reading is lenient, so a format mistake does not hide what a docstring says. For
example, "Arguments:" is read as "Args:" but is also reported as a problem.
"""

import re
from dataclasses import dataclass, field

# Section names in Google style, and other names that mean the same.
SECTION_NAMES = {
    "args": "Args",
    "arguments": "Args",
    "parameters": "Args",
    "params": "Args",
    "returns": "Returns",
    "return": "Returns",
    "yields": "Yields",
    "yield": "Yields",
    "raises": "Raises",
    "raise": "Raises",
    "exceptions": "Raises",
    "attributes": "Attributes",
    "note": "Note",
    "notes": "Note",
    "example": "Example",
    "examples": "Example",
}
# These are also correct, even though they are read under another name.
OTHER_CORRECT_NAMES = {"Notes", "Examples"}
# Each item in these sections starts with a name, such as "x (int): A number."
NAMED_SECTIONS = {"Args", "Raises", "Attributes"}

# Headings may be in bold or be Markdown headings. They can be followed by text.
HEADING = re.compile(r"(?:#+\s*)?\**([A-Za-z]+)\**:\**(?:\s+(\S.*))?")
BULLET = re.compile(r"^(?:[-•]|\*(?=\s))\s*")
ENTRY = re.compile(
    r"`?(\*{0,2}[A-Za-z_][\w.]*(?:(?:,\s*|\s+or\s+)\*{0,2}[A-Za-z_][\w.]*)*)`?"
    r"\s*(?:\(.*?\))?\s*:(?:\s|$)"
)
NAME_SEPARATOR = re.compile(r",\s*|\s+or\s+")

OTHER_STYLE = re.compile(
    r"^\s*(?:[:@](?:param|type|returns?|rtype|raises?)\b|-{3,}\s*$)", re.MULTILINE
)
MARKDOWN = re.compile(r"```|\*\*[^*\s][^*]*\*\*|^#+\s", re.MULTILINE)
CONVERSATION = re.compile(
    r"(?:here(?:'s| is| are)|sure|certainly|below is|okay)\b", re.IGNORECASE
)


@dataclass
class Section:
    name: str
    names: list[str] = field(default_factory=list)  # Only for NAMED_SECTIONS.
    first_line: str = ""  # Can be beside the heading, as in "Returns: None".

    @property
    def has_content(self) -> bool:
        return bool(self.first_line)


@dataclass
class ParsedDocstring:
    summary: str
    sections: list[Section]
    # Each kind of format problem, listed once. Empty if there are none.
    problems: list[str]

    def has_section(self, name: str) -> bool:
        return any(item.name == name and item.has_content for item in self.sections)

    def first_line_of(self, section: str) -> str:
        """Return the first line of the first section of this kind with any text."""
        return next(
            (
                item.first_line
                for item in self.sections
                if item.name == section and item.has_content
            ),
            "",
        )

    def names_in(self, section: str) -> list[str]:
        """Return the names documented in every section of this kind."""
        return [
            name for item in self.sections if item.name == section for name in item.names
        ]


def parse_docstring(text: str) -> ParsedDocstring:
    lines = text.strip().split("\n")
    summary = "" if _read_heading(lines[0]) else lines[0].strip()
    problems = _check_text(text, lines, summary)
    sections: list[Section] = []
    entry_indent: int | None = None

    for number, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())

        heading = _read_heading(line)
        if heading is not None:
            name, written, content = heading
            section = Section(name, first_line=content or "")
            sections.append(section)
            entry_indent = None
            if written != name and written not in OTHER_CORRECT_NAMES:
                problems.append("wrong_section_name")
            if content:
                problems.append("text_beside_section_name")
            if number > 0 and lines[number - 1].strip():
                problems.append("no_blank_line_before_section")
            continue
        if not sections:
            continue  # The summary or description.

        section = sections[-1]
        if indent == 0:
            if section.has_content and not lines[number - 1].strip():
                # Normal text after a section. It does not belong to one.
                sections.append(Section("Text", first_line=stripped))
                continue
            if section.name != "Text":
                problems.append("section_not_indented")
        section.first_line = section.first_line or stripped

        if section.name not in NAMED_SECTIONS:
            continue
        if entry_indent is None:
            entry_indent = indent
        if indent > entry_indent:
            continue  # More about the previous item.
        content = BULLET.sub("", stripped, count=1)
        if content != stripped:
            problems.append("bullet_in_section")
        if entry := ENTRY.match(content):
            section.names.extend(NAME_SEPARATOR.split(entry[1]))
        else:
            problems.append("invalid_item")

    if any(not section.has_content for section in sections):
        problems.append("empty_section")
    names = [section.name for section in sections if section.name != "Text"]
    if len(names) != len(set(names)):
        problems.append("repeated_section")
    return ParsedDocstring(summary, sections, list(dict.fromkeys(problems)))


def _read_heading(line: str) -> tuple[str, str, str | None] | None:
    """Return a section's standard name, its written name and any text after it."""
    if line.startswith((" ", "\t")):
        return None
    match = HEADING.fullmatch(line.strip())
    if match is None or match[1].lower() not in SECTION_NAMES:
        return None
    # With text after it, a lowercase word is more likely to be a sentence.
    if match[2] and not match[1][0].isupper():
        return None
    return SECTION_NAMES[match[1].lower()], match[1], match[2]


def _check_text(text: str, lines: list[str], summary: str) -> list[str]:
    problems = []
    if not summary:
        problems.append("no_summary")
    else:
        if not summary.endswith((".", "!", "?")):
            problems.append("summary_without_punctuation")
        if len(lines) > 1 and lines[1].strip():
            problems.append("no_blank_line_after_summary")
        if CONVERSATION.match(summary):
            problems.append("conversation")
    if OTHER_STYLE.search(text):
        problems.append("other_docstring_style")
    if MARKDOWN.search(text):
        problems.append("markdown")
    if '"""' in text or "'''" in text:
        problems.append("quotes")
    return problems
