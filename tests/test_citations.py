"""Every ``# src: file:first-last anchor`` citation must point at the code it names in the pinned source.

Three levels of checking:

* the comment is well formed (a range, not a single line; nothing silently skipped);
* the anchor (first word of the note) appears in the first lines of the range, so a range cannot
  start far above the code it cites;
* a *whole-definition* citation (the note is a single identifier and the range starts on its
  definition) must end on the definition's closing brace.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "refs" / "pytorch-v2.15.0"
SRC = ROOT / "src" / "frag_tax"
PATTERN = re.compile(r"^#\s*src:\s*(\S+?):(\d+)-(\d+)\s+(\S.*)$")
ANCHOR_WINDOW = 5
"""The anchor must occur within this many lines from the start of the range."""


def _citations() -> list[tuple[Path, int, str]]:
    out = []
    for py in sorted(SRC.rglob("*.py")):
        for n, line in enumerate(py.read_text().splitlines(), 1):
            text = line.strip()
            if text.startswith("# src:"):
                out.append((py, n, text))
    return out


CITES = _citations()


def _code_only(line: str) -> str:
    """Drop string literals and ``//`` comments so braces inside them are not counted."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])*'", "''", line)
    return line.split("//", 1)[0]


def definition_end(lines: list[str], first: int) -> int | None:
    """Line number of the brace that closes the definition starting at line ``first`` (1-based)."""
    depth = 0
    opened = False
    for i in range(first - 1, len(lines)):
        for ch in _code_only(lines[i]):
            if ch == "{":
                depth += 1
                opened = True
            elif ch == "}":
                depth -= 1
        if opened and depth == 0:
            return i + 1
    return None


def is_definition_of(line: str, name: str) -> bool:
    """Whether ``line`` opens the definition of ``name`` (function, method, struct or class)."""
    code = _code_only(line).strip()
    if not re.search(rf"\b{re.escape(name)}\b", code) or code.endswith(";"):
        return False
    if re.match(r"(return|if|while|for|auto|else)\b", code) or "=" in code.split(name)[0]:
        return False
    return code.endswith(("(", "{"))


def test_many_citations_exist() -> None:
    assert len(CITES) >= 60


@pytest.mark.parametrize("cite", CITES, ids=[f"{c[0].name}:{c[1]}" for c in CITES])
def test_citation_points_at_the_cited_code(cite: tuple[Path, int, str]) -> None:
    py, n, text = cite
    m = PATTERN.match(text)
    assert m, f"{py.name}:{n}: malformed citation {text!r} (use '# src: file:first-last anchor')"
    file, first, last, note = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)
    path = REF / file
    assert path.exists(), f"{file} is not in refs/"
    lines = path.read_text().splitlines()
    assert 1 <= first <= last <= len(lines), f"range {first}-{last} outside {file} ({len(lines)} lines)"
    anchor = note.split()[0]
    hits = [i + 1 for i in range(first - 1, last) if anchor in lines[i]]
    assert hits, f"anchor {anchor!r} not found in {file}:{first}-{last}"
    assert hits[0] - first < ANCHOR_WINDOW, (
        f"{file}:{first}-{last}: {anchor!r} first appears at line {hits[0]}; start the range there"
    )
    if note == anchor and is_definition_of(lines[first - 1], anchor):
        end = definition_end(lines, first)
        assert end == last, f"{file}:{first}-{last}: the definition of {anchor!r} ends at line {end}"


def test_definition_helpers() -> None:
    src = ["int f(int a) {", '  const char* s = "}";  // }', "  return a;", "}", "f(1);"]
    assert is_definition_of(src[0], "f") and not is_definition_of(src[4], "f")
    assert definition_end(src, 1) == 4
    assert definition_end(["void g() {"], 1) is None
    assert not is_definition_of("  return f(", "f") and not is_definition_of("x = f(", "f")
