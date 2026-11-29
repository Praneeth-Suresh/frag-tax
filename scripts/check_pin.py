"""Compare the simulator's pinned PyTorch source with another checkout (the "new version" checklist).

Usage::

    python scripts/check_pin.py /path/to/pytorch-checkout          # do the cited anchors still exist?
    python scripts/check_pin.py /path/to/pytorch-checkout --diff   # + which rules changed, which files differ
    python scripts/check_pin.py refs/pytorch-v2.15.0 --diff        # self-check: everything unchanged

Default mode: for each ``# src:`` citation it reports whether the cited file exists, whether the
anchor still appears in the cited line range, and where it moved to if not (exit 1 on any problem).

``--diff`` adds the part that decides what to re-read: every citation is located in the new
tree by name and compared *as code* (comments and blank lines ignored) with the pinned text. A rule
is ``unchanged``, ``moved`` (same code, other lines: update the citation), ``changed`` (re-read it and
update the simulator) or ``missing``. It also lists every vendored file that differs. Exit 1 when any
rule changed or is missing. See ``docs/bumping-pytorch.md``.
"""

from __future__ import annotations

import argparse
import difflib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from frag_tax.pin import CITATION, PINNED_REFS_DIR, RuleStatus, compare_rule, read_lines  # noqa: E402


def citations() -> list[tuple[str, str, int, int, str]]:
    """``(where, file, first, last, anchor note)`` for every ``# src:`` comment in ``sim/``."""
    out = []
    for py in sorted((ROOT / "src" / "frag_tax" / "sim").rglob("*.py")):
        for n, line in enumerate(py.read_text().splitlines(), 1):
            m = CITATION.match(line.strip())
            if m:
                out.append(
                    (
                        f"{py.relative_to(ROOT)}:{n}",
                        m.group(1),
                        int(m.group(2)),
                        int(m.group(3)),
                        m.group(4).strip(),
                    )
                )
    return out


def check(new_root: Path) -> list[str]:
    """Return one line per problem found (empty list = every citation still holds)."""
    problems = []
    for where, file, first, last, note in citations():
        path = new_root / file
        if not path.exists():
            problems.append(f"{where}: {file} not found")
            continue
        lines = path.read_text().splitlines()
        word = note.split()[0]
        if word not in "\n".join(lines[first - 1 : last]):
            moved = [i + 1 for i, text in enumerate(lines) if word in text][:5]
            problems.append(f"{where}: {word!r} not in {file}:{first}-{last}; found at lines {moved}")
    return problems


def rule_statuses(new_root: Path, old_root: Path) -> list[RuleStatus]:
    """Status of every citation in ``new_root`` relative to the pinned text in ``old_root``."""
    out = []
    for where, file, first, last, note in citations():
        old = read_lines(old_root, file)
        assert old is not None, f"{file} is missing from the pinned refs"
        out.append(compare_rule(where, file, note, old, read_lines(new_root, file), first, last))
    return out


def file_diffs(new_root: Path, old_root: Path) -> list[tuple[str, int, int]]:
    """``(file, added, removed)`` for each vendored file that differs in ``new_root``."""
    out = []
    for old_path in sorted(
        p for p in old_root.rglob("*") if p.is_file() and p.name not in ("PIN.md", "LICENSE-PYTORCH")
    ):
        rel = old_path.relative_to(old_root).as_posix()
        new_lines = read_lines(new_root, rel)
        old_lines = old_path.read_text().splitlines()
        if new_lines is None:
            out.append((rel, 0, len(old_lines)))
            continue
        delta = list(difflib.unified_diff(old_lines, new_lines, lineterm="", n=0))
        added = sum(1 for d in delta if d.startswith("+") and not d.startswith("+++"))
        removed = sum(1 for d in delta if d.startswith("-") and not d.startswith("---"))
        if added or removed:
            out.append((rel, added, removed))
    return out


def report(new_root: Path, old_root: Path) -> tuple[str, int]:
    """The ``--diff`` report and the number of rules that need attention."""
    statuses = rule_statuses(new_root, old_root)
    lines = ["== rules (one per # src: citation) =="]
    for s in statuses:
        new = f" -> {s.new_range[0]}-{s.new_range[1]}" if s.new_range and s.new_range != s.old_range else ""
        extra = f"  {s.detail}" if s.detail else ""
        cited = f"{s.file}:{s.old_range[0]}-{s.old_range[1]}{new}"
        lines.append(f"{s.state.upper():12} {s.where}  {cited}  {s.anchor.split()[0]}{extra}")
    lines.append("== vendored files that differ ==")
    diffs = file_diffs(new_root, old_root)
    lines += [f"{f}: +{a} -{r}" for f, a, r in diffs] or ["(none)"]
    attention = sum(1 for s in statuses if s.state in ("changed", "missing", "file-missing"))
    moved = sum(1 for s in statuses if s.state == "moved")
    lines.append(f"{len(statuses)} rule(s): {attention} need re-reading, {moved} only moved")
    return "\n".join(lines), attention


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "new_root", type=Path, help="checkout (or refs directory) of the PyTorch version to compare"
    )
    ap.add_argument(
        "--diff", action="store_true", help="also compare every cited rule as code and list differing files"
    )
    ap.add_argument(
        "--against", type=Path, default=ROOT / PINNED_REFS_DIR, help="the pinned tree (default: refs/)"
    )
    args = ap.parse_args(argv)
    probs = check(args.new_root)
    sys.stdout.write("\n".join(probs) + ("\n" if probs else ""))
    sys.stdout.write(f"{len(probs)} problem(s)\n")
    attention = 0
    if args.diff:
        text, attention = report(args.new_root, args.against)
        sys.stdout.write(text + "\n")
    return 1 if probs or attention else 0


if __name__ == "__main__":
    raise SystemExit(main())
