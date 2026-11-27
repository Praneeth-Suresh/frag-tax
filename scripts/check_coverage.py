"""Coverage gate: 100% line+branch for ``frag_tax/sim`` and >= 90% for the whole package.

Run after ``pytest --cov=frag_tax --cov-branch --cov-report=json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(path: str = "coverage.json") -> int:
    data = json.loads(Path(path).read_text())
    bad = []
    for name, f in data["files"].items():
        if "/frag_tax/sim/" in name.replace("\\", "/"):
            s = f["summary"]
            if s["missing_lines"] or s["missing_branches"]:
                bad.append(f"{name}: {s['missing_lines']} lines, {s['missing_branches']} branches uncovered")
    total = data["totals"]["percent_covered"]
    line_pct = 100.0 * data["totals"]["covered_lines"] / max(data["totals"]["num_statements"], 1)
    sys.stdout.write(f"total {total:.1f}% (lines {line_pct:.1f}%)\n")
    if bad:
        sys.stdout.write("simulator package must be fully covered:\n" + "\n".join(bad) + "\n")
    if line_pct < 90:
        sys.stdout.write("whole-repo line coverage below 90%\n")
    return 1 if bad or line_pct < 90 else 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
