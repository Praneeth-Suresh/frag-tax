"""The PyTorch version the simulator is pinned to, and helpers to compare source trees against it.

The pin is the single place that names the version and commit; ``tests`` check that it agrees with
``refs/pytorch-v2.15.0/PIN.md``. The source helpers find a function in a C++ file and the line where
its body ends, so a citation can be checked and a new release can be diffed rule by rule
(``scripts/check_pin.py``, ``docs/bumping-pytorch.md``). Pure Python, no torch.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from pathlib import Path

PINNED_VERSION = "2.15.0"
PINNED_TAG = "v2.15.0"
PINNED_COMMIT = "31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457"
PINNED_REFS_DIR = f"refs/pytorch-{PINNED_TAG}"

CITATION = re.compile(r"^#\s*src:\s*(\S+?):(\d+)-(\d+)\s+(\S.*)$")
"""``# src: <file>:<first>-<last> <anchor> ...``"""


def code_only(line: str) -> str:
    """Drop string literals and ``//`` comments so braces inside them are not counted."""
    line = re.sub(r'"(?:\\.|[^"\\])*"', '""', line)
    line = re.sub(r"'(?:\\.|[^'\\])*'", "''", line)
    return line.split("//", 1)[0]


def definition_end(lines: list[str], first: int) -> int | None:
    """Line number of the brace that closes the definition starting at line ``first`` (1-based)."""
    depth = 0
    opened = False
    for i in range(first - 1, len(lines)):
        for ch in code_only(lines[i]):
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
    code = code_only(line).strip()
    if not re.search(rf"\b{re.escape(name)}\b", code) or code.endswith(";"):
        return False
    if re.match(r"(return|if|while|for|auto|else)\b", code) or "=" in code.split(name)[0]:
        return False
    return code.endswith(("(", "{"))


def find_definition(lines: list[str], name: str) -> int | None:
    """First line (1-based) that opens the definition of ``name``, or ``None``."""
    for i, line in enumerate(lines, 1):
        if is_definition_of(line, name):
            return i
    return None


def _code_lines(text: list[str]) -> list[tuple[int, str]]:
    """``(line number, normalised code)`` without comments, blank lines or spacing differences, so a
    re-wrapped comment is not a change and any change of code is."""
    out = []
    for n, line in enumerate(text, 1):
        code = code_only(line).strip()
        if code:
            out.append((n, re.sub(r"\s+", " ", code)))
    return out


@dataclass(frozen=True)
class RuleStatus:
    """What happened to one cited piece of PyTorch source in another version."""

    where: str  #: ``src/...py:LINE`` of the citation
    file: str
    anchor: str
    old_range: tuple[int, int]
    state: str  #: ``unchanged`` | ``moved`` | ``changed`` | ``missing`` | ``file-missing``
    new_range: tuple[int, int] | None = None
    detail: str = ""


def _find_block(old: list[str], new: list[tuple[int, str]]) -> int | None:
    """Index in ``new`` where the code lines ``old`` occur contiguously, or ``None``."""
    n = len(old)
    for i in range(len(new) - n + 1):
        if all(new[i + j][1] == old[j] for j in range(n)):
            return i
    return None


def _best_window(
    old: list[str], new: list[tuple[int, str]], word: str, word_at: int
) -> tuple[int, int] | None:
    """The window of ``new`` most similar (as text) to ``old`` among those placed around an occurrence
    of the anchor, as ``(start, end)`` indexes into ``new``; ``None`` when nothing is similar enough."""
    target = "\n".join(old)
    best: tuple[float, int] | None = None
    for i, (_, code) in enumerate(new):
        if word not in code:
            continue
        start = max(0, i - word_at)
        matcher = difflib.SequenceMatcher(
            None, target, "\n".join(c for _, c in new[start : start + len(old)])
        )
        if matcher.real_quick_ratio() < 0.5 or matcher.quick_ratio() < 0.5:
            continue
        if best is None or matcher.ratio() > best[0]:
            best = (matcher.ratio(), start)
    if best is None or best[0] < 0.5:
        return None
    return best[1], best[1] + len(old)


def compare_rule(
    where: str,
    file: str,
    anchor: str,
    old_lines: list[str],
    new_lines: list[str] | None,
    first: int,
    last: int,
) -> RuleStatus:
    """Compare the cited range of the pinned file with the same code in a new version.

    Order of attempts: the same line range (``unchanged``); the cited code found elsewhere as a block
    (``moved``); a whole-definition citation located by the definition's name, or any other citation
    located by the best match around its anchor (``changed`` with the number of differing lines);
    otherwise ``missing``. Comments and blank lines never count as a change.
    """
    old_range = (first, last)
    if new_lines is None:
        return RuleStatus(where, file, anchor, old_range, "file-missing", None, f"{file} does not exist")
    word = anchor.split()[0]
    old_text = old_lines[first - 1 : last]
    old_code = [c for _, c in _code_lines(old_text)]
    new_code = _code_lines(new_lines)
    same = [c for n, c in new_code if first <= n <= last]
    if same == old_code:
        return RuleStatus(where, file, anchor, old_range, "unchanged", old_range)
    at = _find_block(old_code, new_code)
    if at is not None:
        shift = new_code[at][0] - (first - 1 + _code_lines(old_text)[0][0])  # the cited range keeps its shape
        return RuleStatus(
            where, file, anchor, old_range, "moved", (first + shift, last + shift), f"{shift:+d} lines"
        )
    span: tuple[int, int] | None = None
    if anchor == word and is_definition_of(old_lines[first - 1], word):
        start = find_definition(new_lines, word)
        end = definition_end(new_lines, start) if start else None
        span = (start, end) if start and end else None
        found = [c for n, c in new_code if span and span[0] <= n <= span[1]]
    else:
        word_at = next((i for i, (_, c) in enumerate(_code_lines(old_text)) if word in c), 0)
        win = _best_window(old_code, new_code, word, word_at)
        if win:
            span = (new_code[win[0]][0], new_code[min(win[1], len(new_code)) - 1][0])
        found = [c for n, c in new_code if span and span[0] <= n <= span[1]]
    if span is None:
        return RuleStatus(where, file, anchor, old_range, "missing", None, f"{word!r} not found")
    delta = [
        d
        for d in difflib.unified_diff(old_code, found, lineterm="", n=0)
        if d[:1] in "+-" and d[:3] not in ("+++", "---")
    ]
    return RuleStatus(where, file, anchor, old_range, "changed", span, f"{len(delta)} changed line(s)")


def read_lines(root: Path, file: str) -> list[str] | None:
    """Lines of ``root/file`` or ``None`` when it does not exist."""
    path = root / file
    return path.read_text().splitlines() if path.is_file() else None
