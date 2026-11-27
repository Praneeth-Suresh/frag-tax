"""Check every ``# src:`` citation against another checkout of PyTorch (the "new version" checklist).

Usage::

    python scripts/check_pin.py /path/to/pytorch-checkout      # a git checkout of the NEW release
    python scripts/check_pin.py refs/pytorch-v2.15.0           # self-check: must report 0 problems

For each citation it reports whether the cited file exists, whether the anchor still appears in
the cited line range, and where the anchor moved to if not. Moved anchors tell you which rules to
re-read (see ``docs/extending.md``, "Support a new PyTorch version").
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERN = re.compile(r"#\s*src:\s*(\S+?):(\d+)-(\d+)\s*(.*)")


def check(new_root: Path) -> list[str]:
    """Return one line per problem found (empty list = every citation still holds)."""
    problems = []
    for py in sorted((ROOT / "src" / "frag_tax" / "sim").rglob("*.py")):
        for n, line in enumerate(py.read_text().splitlines(), 1):
            m = PATTERN.search(line)
            if not m:
                continue
            file, first, last, anchor = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).split()[:1]
            path = new_root / file
            where = f"{py.relative_to(ROOT)}:{n}"
            if not path.exists():
                problems.append(f"{where}: {file} not found")
                continue
            lines = path.read_text().splitlines()
            word = anchor[0] if anchor else ""
            if word and word not in "\n".join(lines[first - 1 : last]):
                moved = [i + 1 for i, text in enumerate(lines) if word in text][:5]
                problems.append(f"{where}: {word!r} not in {file}:{first}-{last}; found at lines {moved}")
    return problems


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write(__doc__ or "")
        return 2
    probs = check(Path(sys.argv[1]))
    sys.stdout.write("\n".join(probs) + ("\n" if probs else ""))
    sys.stdout.write(f"{len(probs)} problem(s)\n")
    return 1 if probs else 0


if __name__ == "__main__":
    raise SystemExit(main())
