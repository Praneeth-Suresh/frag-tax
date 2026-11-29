"""Generate the rule-to-source citation table from the ``# src:`` comments in ``src/frag_tax/sim``.

Usage: ``python scripts/gen_rule_table.py`` rewrites the block between the markers in
``docs/simulator.md``; ``--check`` exits 1 if the file is out of date (used by a test and CI).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from frag_tax.pin import PINNED_COMMIT  # noqa: E402

SIM = ROOT / "src" / "frag_tax" / "sim"
DOC = ROOT / "docs" / "simulator.md"
BEGIN, END = "<!-- rule-table:begin -->", "<!-- rule-table:end -->"
PATTERN = re.compile(r"#\s*src:\s*(\S+?):(\d+)-(\d+)\s*(.*)")
REPO = f"https://github.com/pytorch/pytorch/blob/{PINNED_COMMIT}"


def table() -> str:
    """Render one Markdown row per citation, sorted by module then line."""
    rows = []
    for py in sorted(SIM.rglob("*.py")):
        for n, line in enumerate(py.read_text().splitlines(), 1):
            m = PATTERN.search(line)
            if m:
                file, a, b, note = m.group(1), m.group(2), m.group(3), m.group(4).strip()
                rel = py.relative_to(ROOT / "src")
                rows.append(f"| `{rel}:{n}` | {note or '-'} | [`{file}` L{a}-{b}]({REPO}/{file}#L{a}-L{b}) |")
    head = "| Simulator code | Rule / function | PyTorch source at the pinned commit |\n|---|---|---|\n"
    return head + "\n".join(rows) + "\n"


def main() -> int:
    text = DOC.read_text()
    new = f"{BEGIN}\n{table()}{END}"
    pat = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    updated = pat.sub(lambda _: new, text)
    if "--check" in sys.argv:
        return 0 if updated == text else 1
    DOC.write_text(updated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
