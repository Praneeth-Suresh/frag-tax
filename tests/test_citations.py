"""Every ``# src: file:first-last anchor`` citation in the simulator must exist in the pinned source."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "refs" / "pytorch-v2.15.0"
SIM = ROOT / "src" / "frag_tax" / "sim"
PATTERN = re.compile(r"#\s*src:\s*(\S+?):(\d+)-(\d+)\s*(.*)")


def _citations() -> list[tuple[Path, int, str, int, int, str]]:
    out = []
    for py in sorted(SIM.rglob("*.py")):
        for n, line in enumerate(py.read_text().splitlines(), 1):
            m = PATTERN.search(line)
            if m:
                out.append((py, n, m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).strip()))
    return out


CITES = _citations()


def test_many_citations_exist() -> None:
    assert len(CITES) >= 60


@pytest.mark.parametrize("cite", CITES, ids=[f"{c[0].name}:{c[1]}" for c in CITES])
def test_citation_range_and_anchor(cite: tuple[Path, int, str, int, int, str]) -> None:
    _, _, file, first, last, anchor = cite
    path = REF / file
    assert path.exists(), f"{file} is not in refs/"
    lines = path.read_text().splitlines()
    assert 1 <= first <= last <= len(lines), f"range {first}-{last} outside {file} ({len(lines)} lines)"
    word = anchor.split()[0] if anchor else ""
    window = "\n".join(lines[first - 1 : last])
    assert not word or word in window, f"anchor {word!r} not found in {file}:{first}-{last}"
